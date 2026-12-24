# Changelog

What changed in each release, and why. Newest first.

## Unreleased

- Reject non-boolean Gamma evaluation results before a guarded action, and
  regression-test error routing and real-agent execution, including streaming.
- Document matching gate/action identity and instance IDs and cluster-key
  migration; retain historical ledger entries unchanged.

## 0.4.0 (2026-12-24, tag `v0.4.0`): works with vsl-core 0.6

**Before:** vsl-maf read an Invariant rule's result by truthiness, so a rule that returned the text `"false"` passed. It required vsl-core `>=0.4,<0.6`.

**After:** a rule must return a boolean, checked with vsl-core's own `require_bool`. NumPy's `True` and `False` count. Anything else raises `TypeError`, and the tool does not run. It requires vsl-core `>=0.6,<0.7`.

**Upgrading:** a rule that returns `0`, `1`, `None` or text must return `True` or `False`. A Gamma threshold must be greater than 1.

With the default `on_denial="abort"` such an error stops the run, like any other failing gate.

## 0.3.2 (2026-12-23, tag `v0.3.2`): Apache License 2.0

**Before:** the MIT License.

**After:** the Apache License 2.0, which also gives users a licence to any patents contributors hold on their work. Nothing else changes: the code behaves as in 0.3.1. `NOTICE` keeps the MIT notice for earlier contributions.

Versions up to 0.3.1 stay under the MIT License.

## 0.3.1 (2026-12-13, tag `v0.3.1`): works with vsl-core 0.5

**Before:** vsl-maf required vsl-core `>=0.4,<0.5`, so it could not be installed next to
vsl-core 0.5.0.

**After:** it requires `>=0.4,<0.6`. vsl-core 0.5.0 adds governance specs (`vsl_core.spec`) and
changes nothing this package uses; the test suite passes against both 0.4 and 0.5. No code
changes.

## 0.3.0 (2026-11-26, tag `v0.3.0`): vsl-core 0.4, no F2 claims

**Before:** vsl-maf required vsl-core `>=0.3,<0.4`. Every example and test passed
`assurance_basis=AssuranceBasis(...)`, and `MAFAdapter` scanned a monitor's or rule's source to
warn when it claimed `F2Modification.FULL` while calling a hosted model API.

**After:** vsl-maf requires vsl-core `>=0.4,<0.5` (checked again on import). Gates are built from
a name, description and monitor or rule, with no assurance claim. The FULL-claim heuristic is
gone: vsl-core 0.4 takes no F2 value, so there is nothing to check. The README, the purchase
approval example and the tests no longer pass `assurance_basis`. The example's tool records itself
with `write_action()` and prints `ledger.enforcement(decision_id)` for each request, and a new
test runs a real MAF `Agent` and checks the ledger reads `BEFORE_ACTION` for an allowed and a
denied purchase.

**Why:** vsl-core 0.4.0 computes whether a gate held before its action from the ledger instead of
taking a declared level. Code still passing `assurance_basis` keeps working, with a
`FutureWarning` from vsl-core.

## 0.2.2 (2026-11-13, tag `v0.2.2`): published on PyPI

The first version on PyPI: `pip install vsl-maf`, which installs vsl-core (`super-semantics-vsl`)
with it. The code is unchanged from 0.2.1.

**Before:** vsl-core came from a GitHub URL pinned to `v0.3.0`, which PyPI does not accept in a
published package, and an application that also installed vsl-core had to name the same URL.

**After:** vsl-core is a normal dependency, `super-semantics-vsl>=0.3,<0.4`, resolved from PyPI; the
README gives `pip install vsl-maf`, its links point to GitHub, and the package lists its repository.
A pushed release tag publishes from GitHub Actions through PyPI Trusted Publishing
(`.github/workflows/publish.yml`), after the tests pass.

**Why:** installs from a registry, with versions an application can share with its own dependencies.

## 0.2.1 (2026-11-12, tag `v0.2.1`): vsl-core pinned to v0.3.0

**Before:** vsl-core was installed from `git+https://github.com/supersemantics/VSL-Core.git`
with no version, so an install took whatever vsl-core's `main` was that day. An application could
not pin vsl-core itself either: pip refuses two different URLs for one package, so pinning
`@v0.3.0` next to this adapter failed to install.

**After:** vsl-core is pinned to its release tag, `...VSL-Core.git@v0.3.0`. An application that
also installs vsl-core names the same URL, tag included.

**Why:** reproducible installs; tested against vsl-core 0.3.0.

## 0.2.0 — denials abort the run; vsl-core 0.2.0 guidance

### Fixed: a denial now reaches the caller of `agent.run()`

**Before:** `VSLFunctionMiddleware` raised the gate's `AutomationDeniedException`. In agent-framework 1.x, MAF's function-invocation loop turns an ordinary exception from function middleware into a tool-error result and keeps running. The tool did not run (F1 held), but `agent.run()` returned normally: the model was told "Error: Function failed." and could retry or carry on, and the README's `try/except AutomationDeniedException` around `agent.run()` never fired. Checked against agent-framework-core 1.25.0 with a real `Agent` and a scripted chat client: a denied $5000 purchase returned a normal result, and the application never saw the denial.

**After:** by default (`on_denial="abort"`) a denial raises `VSLGateDenied`, a subclass of MAF's `MiddlewareFailure`, which MAF propagates to the caller instead of absorbing. `denied.denial` is the original `AutomationDeniedException` or `InvariantViolation`, and `denied.function_name` is the tool that did not run. A gate that fails for any other reason also aborts with `MiddlewareFailure`, so the tool never runs unguarded. `on_denial="return_to_model"` keeps MAF's tool-error behaviour for callers who want the model to explain the refusal.

**Why:** a governance gate the application cannot observe is fail-open at the level of the run, and the documented `except` never fired.

**Breaking:** code that caught `AutomationDeniedException` around `agent.run()` should catch `VSLGateDenied` and read `.denial`. That `except` never fired on agent-framework 1.x anyway.

### Changed: brought in line with vsl-core 0.2.0 and its guidance

- **F2 labels.** The example and the README labelled no-model gates (a confidence gate, a hard cap) `F2Modification.FULL`. F2 is judged at the guarded call, and a gate that only allows or blocks is `NONE` (LOW); they are now `NONE`. The README has the F1/F2 table and the "level is not enforcement" note.
- **Gamma values.** The README example passed a raw confidence with `gamma_threshold=1.0`, and the sample passed a model-supplied 0–10 confidence as `gamma_hat`. Both now use a ratio where 1.0 is break-even (limit ÷ amount, budget ÷ amount), fail closed with 0.0, and keep the threshold above 1.0. A "Writing gate values honestly" section states the rules.
- **Gate-decision records.** The ledger section told readers to hand-write MONITOR/PRE_NODE/VERIFICATION entries. It now uses `write_gate_decision()` from inside the monitor or rule, and the sample records every decision in a JSONL ledger.
- **Handovers.** A new multi-agent section shows `write_handover()` and `caused_by` for agent-to-agent hand-offs (`agent.as_tool()`, workflows). That part needs vsl-core 0.3.0.
- **Requirements.** On import, vsl-maf refuses vsl-core older than 0.2.0. The dependency is now `agent-framework-core>=1.25.0` rather than the full `agent-framework` metapackage.
- The README no longer links a separate hosted ledger package; it names vsl-core's own stores.

### Added

- `MAFAdapter(identity_key=...)`: denials carry the agent's identity instead of the fixed `"vsl-maf"`.
- `tool_arguments(context)`: the tool call's arguments as a dict, whether MAF passes a mapping or a pydantic model.
- The F2 heuristic also flags MAF chat clients (`FoundryChatClient`, `OpenAIChatClient`, ...) and Azure AI inference behind a `FULL` claim.
- `tests/test_real_agent.py`: end-to-end through a real MAF `Agent` and its function-invocation loop, no credentials.

**Tests:** 22 pass with agent-framework-core 1.25.0, against both vsl-core 0.2.0 (`main`) and 0.3.0: 1 conformance, 15 against a mock context, 6 through a real `Agent`. One of the real-Agent tests pins MAF's middleware order (list order). Three of the real-Agent tests fail against 0.1.0, because the denial never reached the caller: the bug above. Not tested: streaming runs, where MAF documents that `MiddlewareFailure` is raised when the stream is consumed.

## 0.1.0

Initial implementation: `MAFAdapter` and `VSLFunctionMiddleware`.
