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
        for key in reversed(keys):
            self.pages.move_to_end(key)
        return pages

    def store(self, system, tokens, kv):
        # A new path shares every immutable ancestor; no mutable tail is cached.
        keys = []
        for end, key in self.path(system, tokens, len(tokens)):
            keys.append(key)
            if key in self.pages:
                continue
            start = end - self.size
            matrices = [{i: mx.contiguous(x[:, :, start:end, :]) for i, x in cache.items()}
                        for cache in (kv.k, kv.v)]
            page = type(kv)(self.size, *matrices)
            nbytes = sum(x.nbytes for cache in matrices for x in cache.values())
            if end // self.size * nbytes > self.budget:
                keys.pop()
                break
            mx.eval(*page.k.values(), *page.v.values())
            self.next_id += 1
            self.pages[key] = self.next_id, page, nbytes
            self.used += nbytes
        ids = tuple(self.pages[key][0] for key in keys)
        # Descendants are always older than their ancestors. Evicting the
        # oldest page cannot orphan a cached branch.
        for key in reversed(keys):
            self.pages.move_to_end(key)
        while self.used > self.budget:
            _, (_, _, released) = self.pages.popitem(last=False)
            self.used -= released
        return ids

    def restore(self, pages):
        def join(field):
            return {i: mx.concatenate([getattr(p, field)[i] for p in pages], axis=2)
                    for i in getattr(pages[0], field)}

        return type(pages[0])(len(pages) * self.size, join("k"), join("v"))
