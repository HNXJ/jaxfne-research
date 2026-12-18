export const meta = {
  name: 'lansa-adjudicate-39ddfed',
  description: 'Blind third-vote adjudication of 17 disputed numeric rows and 11 disputed criterion items for the LANSA manuscript at 39ddfed',
  phases: [
    { title: 'Adjudicate rows', detail: 'one blind third vote per disputed numeric row' },
    { title: 'Adjudicate criteria', detail: 'one blind third scorer per disputed criterion item' },
  ],
}

const SCORE = '/tmp/claude-1000/-mnt-d-jomission/f444cf63-3499-4b62-8fb3-022e4b659be3/scratchpad/score_39ddfed'
const PAPER = SCORE + '/paper/jomission_lansa'
const ADJ = '/tmp/claude-1000/-mnt-d-jomission/f444cf63-3499-4b62-8fb3-022e4b659be3/scratchpad/rescore_39ddfed/adj'
const DATA = '/home/hamm/workspace/dev/jomission-lansa/results/laminar_e2'

const ROWS = [
  ["N0408","sections/methods.tex","100","1"],
  ["N0452","sections/methods.tex","140","4"],
  ["N0518","sections/methods.tex","162","0"],
  ["N0526","sections/methods.tex","177","2"],
  ["N0585","sections/methods.tex","220","-4"],
  ["N0587","sections/methods.tex","220","-19"],
  ["N0588","sections/methods.tex","220","9"],
  ["N0590","sections/methods.tex","220","-4"],
  ["N1065","sections/results.tex","125","10"],
  ["N1068","sections/results.tex","127","0"],
  ["N1333","sections/results.tex","236","10"],
  ["N1334","sections/results.tex","236","12"],
  ["N1539","sections/results.tex","312","4000"],
  ["N1574","sections/results.tex","337","2"],
  ["N1575","sections/results.tex","337","3"],
  ["N1591","sections/results.tex","341","3"],
  ["N2153","sections/supplement.tex","157","1"],
]

const CRIT_ITEMS = [
  { group: 'C2', item: 'C2.1', text: 'C2.1 abstract: each sentence states its finding no more strongly than the verdict and evidence in results and discussion.' },
  { group: 'C2', item: 'C2.2', text: 'C2.2 results and discussion: each verb of demonstration or identification (shows, demonstrates, establishes, confirms, reproduces, identifies, implicates, rules out, excludes) matches the evidence; verdict labels (INCONCLUSIVE, FAIL, untested) are kept where a test is reported.' },
  { group: 'C4', item: 'C4.4', text: 'C4.4 data access: access terms, archive location and DOI are stated, or stated unavailable. A bracketed placeholder such as [MISSING], [UNVERIFIED] or [CHECK] is an incomplete statement and counts as DEFECT.' },
  { group: 'C5', item: 'C5.5', text: 'C5.5 results and discussion agree with each other (same quantity, same attribution, same level).' },
  { group: 'C6', item: 'fig:reference', text: 'fig:reference: one figure label of Criterion C6. Locate the figure by its label in results.tex or supplement.tex; open its PNG with the Read tool. PASS = readable at print size, caption complete (what is plotted, units, n), and traceable to its producer.' },
  { group: 'C6', item: 'fig:weights', text: 'fig:weights: one figure label of Criterion C6. Locate the figure by its label in results.tex or supplement.tex; open its PNG with the Read tool. PASS = readable at print size, caption complete (what is plotted, units, n), and traceable to its producer.' },
  { group: 'C7', item: 'Model', text: 'Model: one Methods subsection of Criterion C7 (sections/methods.tex, the \\subsection titled Model). PASS = a reader could rerun that analysis from Methods and the records table: inputs, parameters, seeds, outputs and the script are named.' },
  { group: 'C8', item: 'abstract', text: 'abstract: prose criterion C8 for the abstract section. PASS = no unasked contrast framing, no hedge words without a stated uncertainty, no slop, no mechanical repetition. Apply the style rules in /home/hamm/.claude/skills/match-writing-style/SKILL.md. Report each instance as a defect with file:line.' },
  { group: 'C8', item: 'introduction', text: 'introduction: prose criterion C8 for the introduction section. PASS = no unasked contrast framing, no hedge words without a stated uncertainty, no slop, no mechanical repetition. Apply the style rules in /home/hamm/.claude/skills/match-writing-style/SKILL.md. Report each instance as a defect with file:line.' },
  { group: 'C8', item: 'supplement', text: 'supplement: prose criterion C8 for the supplement section. PASS = no unasked contrast framing, no hedge words without a stated uncertainty, no slop, no mechanical repetition. Apply the style rules in /home/hamm/.claude/skills/match-writing-style/SKILL.md. Report each instance as a defect with file:line.' },
  { group: 'C8', item: 'backmatter', text: 'backmatter: prose criterion C8 for the backmatter section. PASS = no unasked contrast framing, no hedge words without a stated uncertainty, no slop, no mechanical repetition. Apply the style rules in /home/hamm/.claude/skills/match-writing-style/SKILL.md. Report each instance as a defect with file:line.' },
]

const COMMON = [
  'Manuscript (read only, frozen at commit 39ddfed): ' + PAPER,
  'Repository root (read only): ' + SCORE,
  'Run records and summary JSON (read only): ' + DATA + ' (also results/laminar_e1b and other results folders in /home/hamm/workspace/dev/jomission-lansa/results)',
  'Read values from the source file itself with jq, or with /home/hamm/.venvs/jomission_verify_r2/bin/python -I and json. The manuscript text is never a source.',
  'Do not modify any file under the manuscript, the repository or the data clone. Do not create scratch files anywhere except the output file named below; do all calculations inline in your own reasoning or with a single command that prints to your reply.',
  'You are a blind third adjudicator. You have no other reports and no prior verdicts.',
].join('\n')

const VERDICT_SCHEMA = {
  type: 'object',
  properties: {
    id: { type: 'string' },
    verdict: { type: 'string', enum: ['PASS', 'DEFECT', 'UNKNOWN', 'NA'] },
    source: { type: 'string' },
    source_value: { type: 'string' },
    note: { type: 'string' },
  },
  required: ['id', 'verdict', 'source', 'source_value', 'note'],
}

const CRIT_SCHEMA = {
  type: 'object',
  properties: {
    group: { type: 'string' },
    item: { type: 'string' },
    verdict: { type: 'string', enum: ['PASS', 'DEFECT', 'UNKNOWN'] },
    evidence: { type: 'string' },
  },
  required: ['group', 'item', 'verdict', 'evidence'],
}

function rowPrompt(r, outPath) {
  return [
    'You are a blind numeric-trace adjudicator for one row. Locate the token below in the manuscript at the given file and line, and decide the row from its source.',
    COMMON,
    'Row (read only): id ' + r[0] + ', file ' + r[1] + ', line ' + r[2] + ', token ' + r[3] + '. The file and line point into the manuscript directory ' + PAPER + '.',
    'Decide whether the token is a numeric value the text states about a result, a parameter, a count, a statistic, a sample size or a record. Mark NA only for a list index, a section, figure, table or equation number, a fragment of an identifier, LaTeX syntax, a citation key fragment, or a formula constant such as the 1 in (k+1) that is not a measured value. A parameter such as N = 4000 is a claim.',
    'For a claim, find the source file that holds the value and read it. Compare at the printed precision of the token. For a number written as an exponent or with a sign, check the sign and the exponent. Verdict: PASS = the source holds this value at this precision; DEFECT = a source holds a different value (report it exactly); UNKNOWN = no source located or the value cannot be computed from a stored file. Never PASS by similarity.',
    'Write the result with the Write tool to ' + outPath + ' as JSON: {"id":"' + r[0] + '","verdict":"PASS|DEFECT|UNKNOWN|NA","source":"file:key or line","source_value":"...","note":"..."}. Also return the same fields as the structured result.',
  ].join('\n')
}

function critPrompt(c, outPath) {
  return [
    'You are a blind rubric scorer (third scorer) for one criterion item of the LANSA manuscript at frozen commit 39ddfed. Score this item only.',
    COMMON,
    'The frozen rubric (read only): ' + PAPER + '/quality_rubric.md. Apply it as written.',
    'Item to score: ' + c.text,
    'Return verdict PASS, DEFECT or UNKNOWN (UNKNOWN only when you could not check the item), with evidence (file:line and a short quote or value).',
    'Also write the same JSON with the Write tool to ' + outPath,
  ].join('\n')
}

phase('Adjudicate rows')
const rowRes = await Promise.all(ROWS.map(r => agent(rowPrompt(r, ADJ + '/rows/' + r[0] + '.json'), {
  label: 'adj-row:' + r[0], phase: 'Adjudicate rows', schema: VERDICT_SCHEMA,
})))

phase('Adjudicate criteria')
const critRes = await Promise.all(CRIT_ITEMS.map(c => agent(critPrompt(c, ADJ + '/crit/' + c.group + '_' + c.item.replace(/[^A-Za-z0-9.]+/g, '-') + '.json'), {
  label: 'adj-crit:' + c.item, phase: 'Adjudicate criteria', schema: CRIT_SCHEMA,
})))

const nullRows = rowRes.filter(x => x === null).length
const nullCrit = critRes.filter(x => x === null).length
log('row adjudications null ' + nullRows + ', criterion adjudications null ' + nullCrit)
return { rows: rowRes, crit: critRes }
