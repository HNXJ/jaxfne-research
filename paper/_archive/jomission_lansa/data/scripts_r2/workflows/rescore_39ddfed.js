export const meta = {
  name: 'lansa-rescore-39ddfed',
  description: 'Blind two-pass numeric trace, two-scorer criterion, M2 and M4 gate checks and a fresh M5 review of the LANSA manuscript at 39ddfed under the frozen rubric',
  phases: [
    { title: 'Trace numbers', detail: 'pass 1 (haiku) and pass 2 (sonnet): 62 batches of 40 tokens, blind' },
    { title: 'Criteria', detail: 'two blind scorers per criterion group, M2 and M4 gates' },
    { title: 'Fresh review', detail: 'M5 fresh skeptical reader, no prior reports' },
  ],
}

const SCORE = '/tmp/claude-1000/-mnt-d-jomission/f444cf63-3499-4b62-8fb3-022e4b659be3/scratchpad/score_39ddfed'
const PAPER = SCORE + '/paper/jomission_lansa'
const OUT = '/tmp/claude-1000/-mnt-d-jomission/f444cf63-3499-4b62-8fb3-022e4b659be3/scratchpad/rescore_39ddfed'
const BATCHDIR = '/tmp/claude-1000/-mnt-d-jomission/f444cf63-3499-4b62-8fb3-022e4b659be3/scratchpad/batches_39ddfed'
const DATA = '/home/hamm/workspace/dev/jomission-lansa/results/laminar_e2'
const SRC_WT = '/home/hamm/workspace/dev/jomission-lansa-pree'
const N_BATCH = 62
const names = Array.from({ length: N_BATCH }, (_, i) => 'b' + String(i + 1).padStart(3, '0') + '.tsv')

async function pool(items, fn, n) {
  const out = new Array(items.length)
  let next = 0
  const worker = async () => {
    while (next < items.length) {
      const k = next++
      out[k] = await fn(items[k], k)
    }
  }
  await Promise.all(Array.from({ length: Math.min(n, items.length) }, worker))
  return out
}

const COMMON = [
  'Manuscript (read only, frozen at commit 39ddfed): ' + PAPER,
  'Repository root (read only): ' + SCORE,
  'Run records and summary JSON (read only): ' + DATA + ' (also results/laminar_e1b and other results folders in /home/hamm/workspace/dev/jomission-lansa/results)',
  'Read values from the source file itself with jq, or with /home/hamm/.venvs/jomission_verify_r2/bin/python -I and json. The manuscript text is never a source.',
  'Do not modify any file under the manuscript, the repository or the data clone. Write only the output file named below.',
].join('\n')

function tracePrompt(batch, pass, outPath) {
  const head = pass === 1
    ? 'You are a blind numeric-trace scorer (pass 1).'
    : 'You are an independent blind numeric-trace scorer (pass 2). Derive every value yourself from the source files; do not assume any value.'
  return [
    head,
    COMMON,
    'Batch (read only): ' + BATCHDIR + '/' + batch + ' . Tab-separated columns: id, file, line, token, zone, context. file and line point into the manuscript directory.',
    'For each row:',
    '1. Decide whether the token is a numeric value the text states about a result, a parameter, a count, a statistic, a sample size or a record. Mark NA only for a list index, a section, figure, table or equation number, a fragment of an identifier, LaTeX syntax, or a citation key fragment. A parameter such as N = 4000 is a claim.',
    '2. For a claim, find the source file that holds the value and read it. Compare at the printed precision of the token (rounding to the printed digit is PASS). For a range a--b, each end is its own row. Check the sign and the unit.',
    '3. Verdict: PASS = the source holds this value at this precision. DEFECT = a source holds a different value (report it exactly). UNKNOWN = no source located, or the value cannot be computed from a stored file. Never PASS by similarity; never guess a source.',
    'Write the result with the Write tool to ' + outPath + ' as JSON: {"rows":[{"id":"...","verdict":"PASS|DEFECT|UNKNOWN|NA","source":"file:key or line","source_value":"...","note":"..."}]}, one object per input row, same order, no rows omitted.',
    'Final reply: the output path and the count of each verdict. Nothing else.',
  ].join('\n')
}

const ITEMS_SCHEMA = {
  type: 'object',
  properties: {
    group: { type: 'string' },
    scorer: { type: 'string' },
    items: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          item: { type: 'string' },
          verdict: { type: 'string', enum: ['PASS', 'DEFECT', 'UNKNOWN'] },
          evidence: { type: 'string' },
          defects: { type: 'array', items: { type: 'string' } },
        },
        required: ['item', 'verdict', 'evidence', 'defects'],
      },
    },
  },
  required: ['group', 'scorer', 'items'],
}

const CRIT = [
  {
    id: 'C2', weight: 20, items: ['C2.1', 'C2.2', 'C2.3'],
    body: [
      'Criterion C2 claim-evidence calibration. Items:',
      'C2.1 abstract: each sentence states its finding no more strongly than the verdict and evidence in results and discussion.',
      'C2.2 results and discussion: each verb of demonstration or identification (shows, demonstrates, establishes, confirms, reproduces, identifies, implicates, rules out, excludes) matches the evidence; verdict labels (INCONCLUSIVE, FAIL, untested) are kept where a test is reported.',
      'C2.3 limitations are stated, and the mechanism is framed as tested or hypothesis, not validated (discussion limitations, mechanism paragraphs).',
    ],
  },
  {
    id: 'C3', weight: 15, items: ['C3.1', 'C3.2', 'C3.3', 'C3.4'],
    body: [
      'Criterion C3 statistics. Items:',
      'C3.1 unit of inference (seeds, windows, contacts, runs) is stated for every reported statistic.',
      'C3.2 sidedness is stated for every p-value and every permutation test.',
      'C3.3 multiplicity is addressed (corrected, or stated uncorrected) for every family of comparisons.',
      'C3.4 every reported effect size has an interval or bound, and n.',
    ],
  },
  {
    id: 'C4', weight: 15, items: ['C4.1', 'C4.2', 'C4.3', 'C4.4'],
    body: [
      'Criterion C4 reproducibility. Items:',
      'C4.1 code: every cited script has a commit and blob SHA-1 recorded (records table or data/code_provenance.tsv); check the commit is an ancestor of the remote branch tip with git -C ' + SCORE + ' merge-base --is-ancestor. Check blob with git -C ' + SCORE + ' rev-parse HEAD:path.',
      'C4.2 environment: JaxFNE version, jax and the float32 precision (TF32) statement are stated and agree with the run records.',
      'C4.3 run records and data: every cited record or data file has a hash, or the text states it is unavailable.',
      'C4.4 data access: access terms, archive location and DOI are stated, or stated unavailable. A bracketed placeholder such as [MISSING], [UNVERIFIED] or [CHECK] is an incomplete statement and counts as DEFECT.',
    ],
  },
  {
    id: 'C5', weight: 10, items: ['C5.1', 'C5.2', 'C5.3', 'C5.4', 'C5.5'],
    body: [
      'Criterion C5 internal consistency. Items:',
      'C5.1 text agrees with the figures (values and labels the text cites match what each figure shows).',
      'C5.2 text agrees with the captions.',
      'C5.3 text agrees with the tables.',
      'C5.4 text agrees with the supplement.',
      'C5.5 results and discussion agree with each other (same quantity, same attribution, same level).',
    ],
  },
  {
    id: 'C6', weight: 5, items: ['fig:schema', 'fig:reference', 'fig:scorer', 'fig:scatter', 'fig:weights', 'fig:t8', 'fig:readout', 'fig:csd', 'fig:s-reference', 'fig:seeds', 'fig:s-ladder', 'fig:t1'],
    body: [
      'Criterion C6 figures. One item per figure label listed above. Locate each figure in the manuscript (results.tex or supplement.tex) by its label. Open each PNG with the Read tool (the path is relative to the manuscript directory). Item PASS = readable at print size, caption complete (what is plotted, units, n), and traceable to its producer (a script named in the records table). For fig:s-reference and fig:s-ladder the graphics are given by a macro: resolve it in the source before judging.',
    ],
  },
  {
    id: 'C7', weight: 5, items: ['Model', 'Linear-response framework', 'Single-module tests E0 and E1', 'Readouts', 'Shared scorer', 'Readout ceilings', 'Readout capacity', 'Finite-size ladder', 'Test designs', 'Unplanned runs', 'Data and code'],
    body: [
      'Criterion C7 methods completeness. One item per Methods subsection (sections/methods.tex, each \\subsection), listed above. Item PASS = a reader could rerun that analysis from Methods and the records table: inputs, parameters, seeds, outputs and the script are named.',
    ],
  },
  {
    id: 'C8', weight: 5, items: ['abstract', 'introduction', 'methods', 'results', 'discussion', 'supplement', 'backmatter'],
    body: [
      'Criterion C8 prose. One item per section (abstract, introduction, methods, results, discussion, supplement, backmatter). Read the style rules in /home/hamm/.claude/skills/match-writing-style/SKILL.md and apply them. Item PASS = no unasked contrast framing (not X but Y that the author did not need), no hedge words without a stated uncertainty, no slop, and no mechanical repetition. Report each instance as a defect with file:line.',
    ],
  },
]

const M2 = {
  id: 'M2', items: ['M2'],
  body: [
    'Gate M2 claims within verdicts. Read every sentence in the abstract, results and discussion that claims a result. Compare each claim with its verdict and evidence (verdict labels: INCONCLUSIVE, FAIL, untested). Item M2 PASS = no claim exceeds its verdict. List each claim checked, with its file:line and verdict. Item DEFECT = any claim stronger than its verdict or evidence.',
  ],
}

const M4 = {
  id: 'M4', items: ['M4'],
  body: [
    'Gate M4 cited sources. Rule (frozen rubric): every cited source file is verifiable by hash, or the text states that it is unavailable. Procedure: (1) list every source file, record, script, data file and archive the manuscript cites (Data availability and Code availability in sections/backmatter.tex, the records table, and the Software and Methods paragraphs); (2) find the hash manifest the text names (record D6, under the records table or the data directory of the manuscript) and verify each listed file with sha256sum against the working tree of ' + SCORE + '. Git LFS objects: pointer files in the clone are not content; if a file is an LFS pointer, its content is in the source worktree ' + SRC_WT + ' (working tree, same commit); check its sha256 there and say so in evidence; (3) for each cited file not in the manifest, check whether the text states it is unavailable, and whether that statement is accurate. Item M4 PASS = every cited file is hash-verified or stated unavailable, and every hash matches. DEFECT = a cited file is neither, or a hash mismatches. List each file checked with its result. Write the list to the output file.',
  ],
}

const M5_RULE_NOTE = 'See gate M5 in ' + PAPER + '/quality_rubric.md.'

function critPrompt(g, scorer) {
  return [
    'You are a blind rubric scorer (scorer ' + scorer + ') for the LANSA manuscript at frozen commit 39ddfed. You have no other reports.',
    COMMON,
    'The frozen rubric (read only): ' + PAPER + '/quality_rubric.md. Apply it as written; do not change any gate, weight or threshold.',
    g.body.join('\n'),
    'For each item listed for this group, return one entry: verdict PASS, DEFECT or UNKNOWN (UNKNOWN only when you could not check the item), with evidence (file:line and a short quote or value) and a list of defects with file:line.',
    'Also write the same JSON with the Write tool to ' + OUT + '/crit_' + g.id + '_' + scorer + '.json',
  ].join('\n')
}

phase('Trace numbers')
const jobs = []
for (const b of names) {
  jobs.push({ kind: 't1', b })
  jobs.push({ kind: 't2', b })
}
for (const g of [...CRIT, M2, M4]) for (const s of ['A', 'B']) jobs.push({ kind: 'c', g, s })
jobs.push({ kind: 'm5' })

const results = await pool(jobs, (j) => {
  if (j.kind === 't1') {
    return agent(tracePrompt(j.b, 1, OUT + '/trace1_' + j.b.replace('.tsv', '.json')), {
      label: 'trace1:' + j.b, phase: 'Trace numbers', model: 'haiku',
    })
  }
  if (j.kind === 't2') {
    return agent(tracePrompt(j.b, 2, OUT + '/trace2_' + j.b.replace('.tsv', '.json')), {
      label: 'trace2:' + j.b, phase: 'Trace numbers', model: 'sonnet',
    })
  }
  if (j.kind === 'c') {
    return agent(critPrompt(j.g, j.s), {
      label: 'crit' + j.g.id + ':' + j.s, phase: 'Criteria', schema: ITEMS_SCHEMA,
      model: j.s === 'A' ? undefined : 'sonnet',
    })
  }
  return agent([
    'You are a fresh skeptical reviewer for a journal, with no prior reports. Read the LANSA manuscript at ' + PAPER + ' (main.tex and sections/, tables/). ' + M5_RULE_NOTE,
    'Find every issue a referee would raise: unsupported or overstated claims, numbers that do not match their source, missing statements needed for reproducibility, wrong or missing data access, figure or caption problems. Classify each as major or minor. A major is an issue that would block acceptance as written.',
    'Verdict: PASS if there are zero open majors, DEFECT otherwise. Write your full report to ' + OUT + '/m5_review.md with the Write tool. Return the structured result.',
  ].join('\n'), {
    label: 'm5-fresh-review', phase: 'Fresh review',
    schema: {
      type: 'object',
      properties: {
        verdict: { type: 'string', enum: ['PASS', 'DEFECT'] },
        open_majors: { type: 'integer' },
        majors: { type: 'array', items: { type: 'string' } },
        minors: { type: 'array', items: { type: 'string' } },
      },
      required: ['verdict', 'open_majors', 'majors', 'minors'],
    },
  })
}, 12)

const nullTrace = results.filter((x, k) => jobs[k].kind.startsWith('t') && x === null).length
const nullCrit = results.filter((x, k) => jobs[k].kind === 'c' && x === null).length
const m5 = results[results.length - 1]
log('jobs ' + jobs.length + ', trace null ' + nullTrace + ', criteria null ' + nullCrit + ', m5 ' + (m5 ? m5.verdict : 'null'))
return { jobs: jobs.length, trace_null: nullTrace, crit_null: nullCrit, m5_verdict: m5 ? m5.verdict : null, m5_open_majors: m5 ? m5.open_majors : null }
