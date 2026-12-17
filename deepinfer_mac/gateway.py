"""Streaming front door for independent DeepInfer-Mac replicas on local ports."""
from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import dataclass
from statistics import median
from time import monotonic

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse


@dataclass
class Replica:
    port: int
    pending: int = 0
    completed: int = 0
    failed: int = 0
    latency: float = 0
    retry_at: float = 0
    session: str | None = None
    outstanding: float = 0
    seconds_per_unit: float = 0

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"

    def release(self, start, success, units=1, *, admitted_work=None):
        self.outstanding -= units
        self.pending -= 1
        if success:
            self.completed += 1
            seconds = monotonic() - start
            # Wall time includes waiting behind previously admitted work.
            # Charging all of it to one short request feeds queue delay back
            # into the next admission score a second time.
            sample = seconds / (admitted_work or units)
            self.seconds_per_unit = .75 * self.seconds_per_unit + .25 * sample if self.seconds_per_unit else sample
            self.latency = .75 * self.latency + .25 * seconds if self.latency else seconds

    def unavailable(self):
        self.failed += 1
        self.retry_at = monotonic() + 15
        self.session = None


def request_units(data):
    """Estimate work from serialized prompt size and requested decode budget."""
    try:
        body = json.loads(data)
    except ValueError:
        return 1
    if not isinstance(body, dict):
        return 1
    budget = body.get("max_tokens", body.get("max_output_tokens", body.get("max_completion_tokens")))
    decode = min(4096, budget) if isinstance(budget, int) and budget > 0 else 0
    return max(1, len(data) / 4 + decode)


def reserve(nodes, session, units=1):
    """No await between selection and reservation: a burst sees each prior assignment."""
    available = [n for n in nodes if n.retry_at <= monotonic()]
    if not available:
        return None
    known = [n.seconds_per_unit or n.latency for n in available if n.seconds_per_unit or n.latency]
    initial = median(known) if known else 1

    def score(node):
        queued = node.outstanding if node.pending else 0
        rate = node.seconds_per_unit or node.latency or initial
        if node.seconds_per_unit and node.completed < 4:
            # Do not let one cold-start observation dominate an entire burst.
            rate = (node.completed * rate + (4 - node.completed) * initial) / 4
        work = (queued + units) * rate
        if session and node.session == session:
            work *= .75
        return work, node.completed

    chosen = min(available, key=score)
    chosen.pending += 1
    chosen.outstanding += units
    chosen.session = session
    return chosen


def create_gateway(ports):
    if not ports or len(set(ports)) != len(ports):
        raise ValueError("provide distinct replica ports")
    nodes = [Replica(port) for port in ports]

    @asynccontextmanager
    async def lifespan(app):
        async with httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(1800, connect=2)) as client:
            app.state.client = client
            yield

    app = FastAPI(title="DeepInfer-Mac replicas", lifespan=lifespan)

    async def inspect(node):
        try:
            r = await app.state.client.get(node.url + "/stats", timeout=3)
            r.raise_for_status()
            metrics = r.json()["scheduler"]
        except (httpx.HTTPError, ValueError, KeyError):
            metrics = None
        return dict(port=node.port, pending=node.pending, completed=node.completed, failed=node.failed,
                    latency_s=round(node.latency, 3), outstanding_units=node.outstanding, scheduler=metrics)

    @app.get("/stats")
    async def stats():
        replicas = await asyncio.gather(*(inspect(n) for n in nodes))
        live = [r["scheduler"] for r in replicas if r["scheduler"] is not None]
        counts = {k: sum(m[k] for m in live) for k in
                  ("active", "queued", "max_rows", "batches", "refills", "completed", "store_bytes")}
        return {"replicas": replicas, "scheduler": counts, "online": len(live)}

    @app.get("/v1/models")
    async def models():
        for node in nodes:
            try:
                r = await app.state.client.get(node.url + "/v1/models", timeout=3)
                r.raise_for_status()
                return r.json()
            except httpx.HTTPError:
                continue
        return JSONResponse({"error": "no available replicas"}, status_code=503)

    @app.post("/v1/chat/completions")
    @app.post("/v1/messages")
    @app.post("/v1/responses")
    async def forward(request: Request):
        client = app.state.client
        data = await request.body()
        units = request_units(data)
        session = request.headers.get("x-deepinfer-session")
        for _ in nodes:
            node = reserve(nodes, session, units)
            if not node:
                break
            admitted_work = node.outstanding
            start = monotonic()
            try:
                query = client.build_request(request.method, node.url + request.url.path, content=data,
                                             headers={"content-type": "application/json"})
                response = await client.send(query, stream=True)
            except (httpx.ConnectError, httpx.ConnectTimeout):
                # Only retry before any request was sent. Never replay a partial generation.
                node.release(start, False, units)
                node.unavailable()
                continue
            except httpx.HTTPError:
                node.release(start, False, units)
                node.unavailable()
                return JSONResponse({"error": "replica failed during request"}, status_code=502)
            except BaseException:
                node.release(start, False, units)
                raise

            async def relay():
                complete = False
                try:
                    async for chunk in response.aiter_bytes():
                        yield chunk
                    complete = response.is_success
                except httpx.HTTPError:
                    node.unavailable()
                    raise
                finally:
                    node.release(start, complete, units, admitted_work=admitted_work)
                    await response.aclose()

            return StreamingResponse(relay(), status_code=response.status_code,
                                     headers={"content-type": response.headers["content-type"],
                                              "x-deepinfer-replica": str(node.port)})
        return JSONResponse({"error": "no available replicas"}, status_code=503)

    return app
