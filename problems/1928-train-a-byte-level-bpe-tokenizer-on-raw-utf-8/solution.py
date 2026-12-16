def _merge(chunk, pair, byte):
    out = []
    i = 0
    while i < len(chunk):
        if i+1 < len(chunk) and (chunk[i], chunk[i+1]) == pair:
            out.append(byte)
            i += 2
        else:
            out.append(chunk[i])
            i += 1
    return out

def train_byte_bpe(chunks, vocab_size):
    """Return the list of (left, right) merges learned on a list of bytes chunks."""
    if vocab_size < 256:
        raise ValueError("vocab_size must be greater than 256.")

    import collections
    chunk_freq = collections.Counter(chunks)
    seqs = [[bytes([a]) for a in list(chunk)] for chunk in chunk_freq]
    merges = []
    for new_id in range(256, vocab_size):
        pairs = collections.Counter()
        for seq, w in zip(seqs, chunk_freq.values()):
            for pair in zip(seq, seq[1:]):
                pairs[pair] += w # A chunk that occurs w times counts w times
        if not pairs:
            break # nothing left to merge 
        pair = min(pairs, key=lambda p: (-pairs[p], p)) # get pair with highest count but smallest part bytes
        merges.append(pair)
        seqs = [_merge(seq, pair, b"".join(pair)) for seq in seqs]
    return merges


def bpe_encode(data, merges):
    """Return the list of bytes tokens for one chunk, applying the merges in order."""
    rank = {pair: i for i, pair in enumerate(merges)}
    chunk = [bytes([c]) for c in list(data)]
    while len(chunk) > 1:
        # The lowest-rank merge applicable anywhere in this chunk
        pair = min(zip(chunk, chunk[1:]), key=lambda p: rank.get(p, float('inf')))
        if pair not in rank:
            break
        chunk = _merge(chunk, pair, b"".join(pair))
    return chunk
