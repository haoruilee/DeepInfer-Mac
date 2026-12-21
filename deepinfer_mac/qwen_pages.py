"""Immutable prompt pages for the single-owner Qwen worker."""
from collections import OrderedDict

import mlx.core as mx


class PromptPages:
    """Radix tree with one edge per complete token page and leaf-first LRU eviction."""

    def __init__(self, page_size=64, budget=256 << 20):
        self.size = page_size
        self.budget = budget
        self.pages = OrderedDict()
        self.used = 0
        self.next_id = 0

    def path(self, system, tokens, stop):
        parent = system
        for end in range(self.size, stop + 1, self.size):
            key = (parent, tuple(tokens[end-self.size:end]))
            yield end, key
            parent = self.pages[key][0]

    def lookup(self, system, tokens):
        pages = []
        keys = []
        for _, key in self.path(system, tokens, len(tokens) - 1):
            if key not in self.pages:
                break
            keys.append(key)
            pages.append(self.pages[key][1])
        self._touch(keys)
        return pages

    def lookup_complete(self, system, tokens):
        """Restore an exact prompt's original KV and first greedy token."""
        keys, pages = [], []
        for _, key in self.path(system, tokens, len(tokens)):
            entry = self.pages.get(key)
            if entry is None:
                return None
            keys.append(key)
            pages.append(entry[1])
        if not keys:
            return None
        key = (self.pages[keys[-1]][0], tuple(tokens[len(keys) * self.size:]))
        entry = self.pages.get(key)
        if entry is None:
            return None
        keys.append(key)
        if entry[1] is not None:
            pages.append(entry[1])
        self._touch(keys)
        return entry[3], pages

    def _touch(self, keys):
        for key in reversed(keys):
            self.pages.move_to_end(key)

    @staticmethod
    def _copy(kv, start, end):
        page = kv.span(start, end)
        if hasattr(page, "qk"):
            page.qk = {i: mx.contiguous(x) for i, x in page.qk.items()}
            page.qv = {i: mx.contiguous(x) for i, x in page.qv.items()}
            nbytes = sum(x.nbytes for cache in (page.qk, page.qv) for x in cache.values())
            return page, nbytes
        if hasattr(page, "q8_layer"):
            nbytes = sum(x.nbytes for i in getattr(page, "_pages", {}) for x in page.q8_layer(i))
            return page, nbytes
        page.k = {i: mx.contiguous(x) for i, x in page.k.items()}
        page.v = {i: mx.contiguous(x) for i, x in page.v.items()}
        nbytes = sum(x.nbytes for cache in (page.k, page.v) for x in cache.values())
        return page, nbytes

    def _insert(self, key, page, nbytes, first=None):
        if page is not None:
            if hasattr(page, "qk"):
                mx.eval(*page.qk.values(), *page.qv.values())
            elif hasattr(page, "q8_layer"):
                for i in getattr(page, "_pages", {}):
                    mx.eval(*page.q8_layer(i))
            else:
                mx.eval(*page.k.values(), *page.v.values())
        self.next_id += 1
        self.pages[key] = self.next_id, page, nbytes, first
        self.used += nbytes

    def store(self, system, tokens, kv, first=None):
        # A new path shares every immutable ancestor.
        keys = []
        for end, key in self.path(system, tokens, len(tokens)):
            keys.append(key)
            if key in self.pages:
                continue
            start = end - self.size
            page, nbytes = self._copy(kv, start, end)
            if end // self.size * nbytes > self.budget:
                keys.pop()
                break
            self._insert(key, page, nbytes)
        ids = tuple(self.pages[key][0] for key in keys)
        # A terminal key (fewer than one page of tokens) shares its complete
        # ancestor pages and retains the final tail and already-computed token.
        # Charge tails to the same byte budget as ordinary prefix pages.
        if first is not None and keys and len(keys) == len(tokens) // self.size:
            end = len(keys) * self.size
            key = (ids[-1], tuple(tokens[end:]))
            if key not in self.pages:
                tail, nbytes = self._copy(kv, end, len(tokens)) if end < len(tokens) else (None, 0)
                if sum(self.pages[k][2] for k in keys) + nbytes <= self.budget:
                    self._insert(key, tail, nbytes, first)
            if key in self.pages:
                keys.append(key)
        # Descendants are always older than their ancestors. Evicting the
        # oldest page cannot orphan a cached branch.
        self._touch(keys)
        while self.used > self.budget:
            _, (_, _, released, _) = self.pages.popitem(last=False)
            self.used -= released
        return ids

    def restore(self, pages):
        if hasattr(pages[0], "qk"):
            def join_q(field):
                return {i: mx.concatenate([getattr(p, field)[i] for p in pages], axis=2)
                        for i in getattr(pages[0], field)}
            return type(pages[0])(sum(page.length for page in pages), join_q("qk"), join_q("qv"), pages[0].dim)
        if hasattr(pages[0], "q8_layer"):
            from .paged_attention import QuantizedPrefixKV

            layers = list(getattr(pages[0], "_pages", {}))
            qk = {i: mx.concatenate([p.q8_layer(i)[0] for p in pages], axis=2) for i in layers}
            qv = {i: mx.concatenate([p.q8_layer(i)[1] for p in pages], axis=2) for i in layers}
            return QuantizedPrefixKV(sum(page.length for page in pages), qk, qv, pages[0].dim)

        def join(field):
            return {i: mx.concatenate([getattr(p, field)[i] for p in pages], axis=2)
                    for i in getattr(pages[0], field)}

        return type(pages[0])(sum(page.length for page in pages), join("k"), join("v"))
