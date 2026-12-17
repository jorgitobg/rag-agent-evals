# Data provenance and attribution

**Fuente: Agencia Estatal Boletín Oficial del Estado** — https://www.boe.es

## Corpus (`data/boe/*.xml`)

- 11 BOE disposition documents in the official XML format, **unmodified**.
- Origin: `https://www.boe.es/diario_boe/xml.php?id=<ID>`; identifiers come from the BOE daily
  summary of 2026-11-03 (`https://www.boe.es/datosabiertos/api/boe/sumario/20261103`).
- The files were first collected for the public project `jorgitobg/sovereign-rag`
  (Apache-2.0), which documents the selection criteria: institutional and normative
  documents only (job-call extracts by public bodies, a judicial-body agreement, a
  bilateral-commission agreement, a court summons notice); documents listing candidates or
  other private individuals were excluded. The only personal names present are those of
  public office-holders who sign each resolution.
- IDs: BOE-A-2026-23033, -23037, -23041, -23045, -23049, -23053, -23057, -23061, -23065,
  -23085, -23097.

## Licence of the data

Reuse of information published in the BOE electronic office is allowed under the Agency's
standard reuse conditions (Resolución de 27 de junio de 2024): attribution to the *Agencia
Estatal Boletín Oficial del Estado* and no alteration of the meaning of the information.
Legislative texts are in the public domain (art. 13, Spanish Intellectual Property Law).
The Apache-2.0 licence of this repository covers the **code** and the evaluation dataset
annotations, not the BOE texts themselves.

## Evaluation dataset (`data/eval/questions.jsonl`)

- `origin = "sovereign-rag"`: the 40 hand-written questions (26 answerable, 14 out-of-corpus)
  of `jorgitobg/sovereign-rag` (`src/sovereign_rag/data/golden.jsonl`), reused with their gold
  document ids and expected-answer strings.
- `origin = "derived"`: additional questions written for this repository by reading the same
  11 documents. Each carries an `expect` string that is verified by a unit test to occur
  verbatim (after whitespace/case normalisation) in its gold document.
- Gold labels are document ids (`BOE-A-...`). Chunk-level "evidence hit" is computed by a script
  (does a retrieved chunk contain the `expect` string?), never hand-labelled.
