from collections import Counter


class SimpleVocab:
    """Small torchtext-compatible vocabulary used when torchtext is unavailable."""

    def __init__(self, tokens, specials=None):
        specials = list(specials or [])
        ordered_tokens = list(specials)
        ordered_tokens.extend(token for token in tokens if token not in specials)
        self._stoi = {token: index for index, token in enumerate(ordered_tokens)}
        self._default_index = None

    def __len__(self):
        return len(self._stoi)

    def __getitem__(self, token):
        if token in self._stoi:
            return self._stoi[token]
        if self._default_index is None:
            raise KeyError(token)
        return self._default_index

    def __call__(self, tokens):
        return self.lookup_indices(tokens)

    def set_default_index(self, index):
        self._default_index = index

    def lookup_indices(self, tokens):
        return [self[token] for token in tokens]


def build_vocab_from_iterator(iterator, specials=None):
    counter = Counter()
    for sequence in iterator:
        counter.update(sequence)
    # Match torchtext's default ordering: descending frequency, then token.
    tokens = sorted(counter, key=lambda token: (-counter[token], token))
    return SimpleVocab(tokens, specials=specials)
