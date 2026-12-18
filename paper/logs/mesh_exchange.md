# Four-process TCP exchange on one M4 Air

Run [mesh_exchange.py](../../experiments/mesh_exchange.py) with
`PYTHONPATH=. python experiments/mesh_exchange.py 16890`. Each rank
exchanges three nonempty arrays and one empty array with every other
rank over loopback. The benchmark checks the received arrays, warms up
eight exchanges, then reports the slowest rank's mean over 200 exchanges.
Payload sizes exclude metadata. A = b97f264, B = persistent workers
with vectored send and receive. All times in ms.

| Bytes per peer | A | B | B | A | Ratio of summed times |
|---:|---:|---:|---:|---:|---:|
| 8,320 | 0.5224 | 0.1931 | 0.1950 | 0.4917 | 2.61× |
| 131,200 | 0.5580 | 0.2456 | 0.2490 | 0.5496 | 2.24× |

These results isolate host-side exchange over loopback. Physical link and model-step costs use the following separate measurements.

The later [physical Wi-Fi and Thunderbolt link probes](night18/mesh-wifi-bridge-link.jsonl)
and [matched pipeline transport measurements](night18/#lossless-stage-activations-on-wi-fi)
report actual link conditions and model-step effects separately.
