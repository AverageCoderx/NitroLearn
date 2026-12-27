# ruff: noqa
from rlgym_learn import LearningCoordinator, LearningCoordinatorConfigModel, ProcessConfigModel
from rlgym_learn_algos.ppo import (
    ExperienceBufferConfigModel,
    GAETrajectoryProcessorConfigModel,
    PPOAgentControllerConfigModel,
    PPOLearnerConfigModel,
)
from src.env import build_rlgym_v2_env

if __name__ == "__main__":
    config = LearningCoordinatorConfigModel(
        process_config=ProcessConfigModel(n_proc=32),
        agent_controller_config=PPOAgentControllerConfigModel(
            timesteps_per_iteration=100_000,
            learner_config=PPOLearnerConfigModel(
                ent_coef=0.01,
                n_epochs=2,
                batch_size=100_000,
                n_minibatches=2,
                optimizer_named_parameter_group_kwargs={"actor": {"lr": 5e-5}, "critic": {"lr": 6e-5}},
            ),
            experience_buffer_config=ExperienceBufferConfigModel(
                max_size=100_000, trajectory_processor_config=GAETrajectoryProcessorConfigModel(gamma=0.995)
            ),
        ),
    )
    LearningCoordinator(build_rlgym_v2_env, config=config).start()
