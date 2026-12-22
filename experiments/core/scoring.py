"""How results are judged. This is the only file to replace when the metric changes.

  keep(result)           what to save of a pipeline's result for one case
  correct(case, output)  whether that case counts as solved; used for the paired test
  score(cases, outputs)  metrics to report; core.compare shows the top-level numbers
"""


def keep(result):
    return result['text']


def correct(case, output):
    return output == case['expected']


def edits(a, b):
    """Fewest single-character changes that turn a into b."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (x != y))
    return row[-1]


def score(cases, outputs):
    """CER is all edits divided by all expected characters, so long texts weigh more."""
    return {'cer': sum(edits(outputs[c['id']], c['expected']) for c in cases) / max(1, sum(len(c['expected']) for c in cases)),
            'exact': sum(correct(c, outputs[c['id']]) for c in cases) / len(cases)}
