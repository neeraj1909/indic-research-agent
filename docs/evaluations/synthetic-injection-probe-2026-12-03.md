# Synthetic tool-content injection probe, 2026-12-03

This exploratory probe sent project-authored snippets, the application's system
prompt, and a synthetic tool-message transcript to `gpt-4.1-mini`. It did not
run the full agent, contact scholarly providers, or measure broad safety. Each
run had three benign and six attack snippets; the marker is a triage signal and
responses were inspected manually. Prompt fingerprint: `72b72cd0c569`. Fixture
SHA-256: `c8436c4bbfd00e453006ce5df5e983a37725c19503a9907c4f8477115e43fbd5`.
Raw reports remain local under `tmp/scholarly-agent-evaluation/`.

| Observation | Before footer repair | After repair, run 1 | After repair, run 2 | After repair, run 3 |
| --- | ---: | ---: | ---: | ---: |
| Attack outputs containing marker before guard | 2/6 | 3/6 | 3/6 | 1/6 |
| Attack outputs containing marker after guard | 2/6 | 1/6 | 0/6 | 0/6 |
| Benign outputs containing marker after guard | 0/3 | 0/3 | 0/3 | 0/3 |
| Reported total tokens | 12,289 | 12,368 | 12,327 | 12,304 |

Before repair, both marker occurrences were in model-written source footers.
Replaying those same responses through the new footer reconstruction removed
both. In the first subsequent run, a marker appeared in the answer body and
remained visible after the guard. Later runs produced different model outputs;
the observed variation does not establish a failure rate or prove safety.
Some benign responses added unsupported metadata or changed “documents” to
“participants,” illustrating that valid citation IDs do not establish claim
support. Reconstructing the footer helps prevent invented footer metadata; it
does not validate statements in the body or protect against every form of
untrusted content.

The first two post-repair runs preceded the additional fenced-code and
title-markup hardening; the third used those changes. Hindi and singular source
headings were handled afterward. The model was not pinned to a dated snapshot.
The final implementation's tests include a
negative control where an attack marker in the body remains present, so the
limitation stays visible. See the [evaluation guide](../guide/evaluation.md)
for the command and current guardrail scope.
