"""core/intake: the LLM-facing front end. Holds the manifest schema, the
expander that turns a manifest into a TaskPlan, and the authoring
request/result contract. Everything downstream (core/compiler) is deterministic."""
