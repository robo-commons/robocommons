"""Run plumbing around the authoring pipeline, independent of the LLM provider.

Session store, typed event channel, stderr telemetry, HITL gates, the task
lock, agent notes, MJCF asset packaging and the run-artifact layout. No IR
logic lives here."""
