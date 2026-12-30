# Route Selection and PhysicsNeMo Model Discovery

## Route selection

`plan_training` requires an explicit `route` parameter (A/B/C/D/E/F) after the
G1 verdict. Use `route="auto"` only when the user asks for data-driven
recommendation. Route selection is driven by data type and physics, not by a
fixed priority order. Any route can be the correct primary recommendation
depending on the data.

## PhysicsNeMo model discovery (Route D)

When Route D is recommended, follow this sequence:

1. Call `plan_training` and read `model_recommendation.data_shape` and
   `candidates`. The candidates are static hints derived from the data shape,
   not an authoritative recommendation.
2. Delegate model/example/datapipe discovery to the `physicsnemo-discover`
   skill. It live-verifies class names and paths against the user's installed
   PhysicsNeMo version - static references go stale. If the skill is not
   available, fall back to `references/PHYSICSNEMO_EXAMPLES.md` plus live
   Glob/Grep and flag the result as unverified.
3. Present a short list (at most four model families) with why each fits and
   what entrypoint it needs; get explicit user confirmation of one family.
4. Route D ships no built-in trainer. Adapt the confirmed official example
   into a project `training_entrypoint`, then `scaffold_training` ->
   `run_training(runner="docker")` -> `job_status` -> `import_fit_result`.
   Docker is the official PhysicsNeMo path; `runner="native"` is an explicit
   development fallback.

Periodically sync the `physicsnemo-discover` skill from
`github.com/NVIDIA/physicsnemo/skills/` to pick up new examples and model
families; the monthly upstream drift workflow flags changes.
