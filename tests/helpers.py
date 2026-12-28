from __future__ import annotations

import hashlib
import math

from src.c2me.comms import make_envelope_id, make_episode_id, make_experience_id
from src.c2me.data_model import Experience, ExperienceEnvelope, StructuralCode


def make_experience(
    run_id: str = "run",
    env_id: str = "CartPole-v1",
    seed: int = 7,
    episode: int = 0,
    agent_id: int = 0,
    index: int = 0,
    state: object = 0,
    action: int = 0,
    reward: float = 1.0,
    next_state: object = 1,
    done: bool = True,
    ue_uncertainty: float | None = None,
    episode_reward: float = 500.0,
) -> Experience:
    episode_id = make_episode_id(run_id, env_id, seed, episode, agent_id)
    return Experience(
        experience_id=make_experience_id(run_id, episode_id, agent_id, index),
        envelope_id=make_envelope_id(run_id, episode_id, agent_id, attempt=index + 1),
        episode_id=episode_id,
        run_id=run_id,
        experiment_id="E1",
        env_id=env_id,
        seed=seed,
        episode=episode,
        agent_id=agent_id,
        state=state,
        action=action,
        reward=reward,
        next_state=next_state,
        done=done,
        ue_uncertainty=float(episode if ue_uncertainty is None else ue_uncertainty),
        episode_reward=episode_reward,
        episode_length=10,
        environment_steps=10 * (episode + 1),
    )


def make_envelope(experiences: list[Experience], attempt: int = 1) -> ExperienceEnvelope:
    first = experiences[0]
    return ExperienceEnvelope(
        envelope_id=first.envelope_id if attempt == 1 else make_envelope_id(
            first.run_id, first.episode_id, first.agent_id, attempt=attempt
        ),
        episode_id=first.episode_id,
        env_id=first.env_id,
        seed=first.seed,
        episode=first.episode,
        agent_id=first.agent_id,
        episode_reward=first.episode_reward,
        experiences=experiences,
        attempt=attempt,
    )


def _unit(vector: tuple[float, ...]) -> tuple[float, ...]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return (1.0,) + (0.0,) * (len(vector) - 1)
    return tuple(v / norm for v in vector)


def _embed(env_id: str, state: object, next_state: object, dim: int = 8) -> tuple[float, ...]:
    payload = f"{env_id}|{state!r}|{next_state!r}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    vector = tuple(((digest[i % len(digest)] / 255.0) * 2.0 - 1.0) for i in range(dim))
    return _unit(vector)


class DummyEncoder:
    encoder_id = "dummy_test_encoder"
    encoder_version = "0.1"
    dim = 8

    def encode_context(
        self,
        env_id: str,
        agent_id: int,
        episode: int,
        state: object,
        action: object,
        reward: float,
        next_state: object,
        done: bool,
    ) -> StructuralCode:
        vector = _embed(env_id, state, next_state, self.dim)
        return StructuralCode(
            encoder_id=self.encoder_id,
            encoder_version=self.encoder_version,
            vector=vector,
            dim=self.dim,
            norm=math.sqrt(sum(v * v for v in vector)),
        )

    def encode_experience(self, experience: Experience) -> StructuralCode:
        vector = _embed(experience.env_id, experience.state, experience.next_state, self.dim)
        return StructuralCode(
            encoder_id=self.encoder_id,
            encoder_version=self.encoder_version,
            vector=vector,
            dim=self.dim,
            norm=math.sqrt(sum(v * v for v in vector)),
        )

    def similarity(self, left: StructuralCode, right: StructuralCode) -> float:
        if len(left.vector) != len(right.vector):
            return 0.0
        return sum(a * b for a, b in zip(left.vector, right.vector))

    def update(self, *args: object, **kwargs: object) -> None:
        return None

    def save(self, path: object) -> None:
        return None

    def load(self, path: object) -> None:
        return None
