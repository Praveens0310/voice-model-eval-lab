"""WER / CER via Levenshtein alignment with substitution/deletion/insertion counts."""
import re


def normalize(text: str) -> str:
    text = text.lower().replace("’", "'")
    text = re.sub(r"[^a-z0-9' ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _align(ref, hyp):
    """Return (subs, dels, ins, pairs) for token lists ref/hyp."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    subs = dels = ins = 0
    pairs = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i - 1] == hyp[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            i, j = i - 1, j - 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            subs += 1
            pairs.append((ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            dels += 1
            pairs.append((ref[i - 1], None))
            i -= 1
        else:
            ins += 1
            pairs.append((None, hyp[j - 1]))
            j -= 1
    return subs, dels, ins, list(reversed(pairs))


def wer(reference: str, hypothesis: str) -> dict:
    ref, hyp = normalize(reference).split(), normalize(hypothesis).split()
    subs, dels, ins, pairs = _align(ref, hyp)
    errors = subs + dels + ins
    return {
        "wer": errors / len(ref) if ref else (0.0 if not hyp else 1.0),
        "substitutions": subs, "deletions": dels, "insertions": ins,
        "ref_words": len(ref), "errors": errors, "error_pairs": pairs,
    }


def cer(reference: str, hypothesis: str) -> dict:
    ref, hyp = list(normalize(reference)), list(normalize(hypothesis))
    subs, dels, ins, _ = _align(ref, hyp)
    errors = subs + dels + ins
    return {
        "cer": errors / len(ref) if ref else (0.0 if not hyp else 1.0),
        "substitutions": subs, "deletions": dels, "insertions": ins,
        "ref_chars": len(ref), "errors": errors,
    }
