"""CSV schemas for EF-OnTL experiment recording (observer-only, no algorithm impact)."""

METHOD = "EF-OnTL"

EPISODES_COLUMNS = [
    "run_id",
    "environment",
    "method",
    "seed",
    "episode",
    "agent_id",
    "episode_reward",
    "episode_length",
    "environment_steps",
    "training_loss",            # unavailable (DDQNAgent.train() does not expose it) -> empty
    "average_uncertainty",      # available from transfer buffer
    "episode_duration_seconds",
    "timestamp",
]

# One row per candidate agent per transfer event (selection context captured from existing flow)
SOURCE_SELECTION_COLUMNS = [
    "run_id",
    "seed",
    "episode",
    "transfer_event_id",
    "candidate_agent_id",
    "candidate_agent_name",
    "is_selected_source",
    "source_uncertainty",       # avg uncertainty used by avg_uncertainty SS
    "source_recent_reward",     # evaluation metric only (NOT used by SS)
    "source_rank",              # evaluation metric only (NOT used by SS); rank by recent reward desc
    "number_of_candidates",
    "selection_method",
]

# One row per (event, destination agent)
TRANSFER_EVENTS_COLUMNS = [
    "transfer_event_id",
    "run_id",
    "episode",
    "source_agent_id",
    "source_agent_name",
    "destination_agent_id",
    "destination_agent_name",
    "transfer_frequency",
    "transfer_content_selection_method",
    "available_experiences",     # candidates in source buffer considered (len(buffer) at event)
    "requested_experiences",     # budget requested B' = min(batch_transfer_size, available_experiences)
    "selected_experiences",      # selected for learning under original rule (inferred)
    "learned_experiences",       # effectively learned by target; inferred (learn_from_samples has no return)
    "learned_experiences_inferred",  # true when learned_experiences is inferred, not directly measured
    "returned_candidates_count", # raw value returned by original transfer_higher_delta_confidence (len(sorted candidates))
    "transfer_duration_seconds",
    "transfer_status",
]

RUN_SUMMARY_COLUMNS = [
    "run_id",
    "environment",
    "method",
    "seed",
    "config_name",
    "config_path",
    "git_commit",
    "git_branch",
    "git_dirty",
    "git_diff_hash",
    "start_time",
    "end_time",
    "status",
    "error_message",
    "num_episodes",
    "num_agents",
    "total_environment_steps",
    "total_transfer_events",
    "total_transferred_experiences",  # sum of learned_experiences (inferred) over events
    "wall_clock_seconds",
]

INDEX_COLUMNS = [
    "run_id",
    "environment",
    "method",
    "seed",
    "config_name",
    "status",
    "start_time",
    "end_time",
    "results_dir",
]
