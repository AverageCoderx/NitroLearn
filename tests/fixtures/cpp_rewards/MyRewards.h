// Written for NitroLearn's tests: rewards as people write them for GigaLearn.
#pragma once
#include <RLGymCPP/Rewards/Reward.h>
#include <unordered_map>

#define NEAR_DISTANCE 900.f

namespace RLGC {
	constexpr float HALF_FIELD = CommonValues::BACK_WALL_Y / 2;

	inline float Closeness(const Vec& a, const Vec& b, float range = 2000.f) {
		return RS_CLAMP(1.f - a.Dist(b) / range, 0.f, 1.f);
	}

	class SpeedTowardBallReward : public Reward {
	public:
		virtual float GetReward(const Player& player, const GameState& state, bool isFinal) override {
			Vec dirToBall = (state.ball.pos - player.pos).Normalized();
			float speed = player.vel.Dot(dirToBall);
			return RS_MAX(0, speed) / CommonValues::CAR_MAX_SPEED;
		}
	};

	// Pays a touch high in the air, less for every touch in a row
	class AerialTouchReward : public Reward {
	protected:
		std::unordered_map<uint32_t, int> touches;
		float minHeight, decay = 0.7f;

	public:
		AerialTouchReward(float minHeight = 150.0f) : minHeight(minHeight) {}

		virtual void Reset(const GameState& initialState) override {
			touches.clear();
		}

		virtual float GetReward(const Player& player, const GameState& state, bool isFinal) override {
			if (player.isOnGround) {
				touches[player.carId] = 0;
				return 0;
			}
			if (!player.ballTouchedStep || state.ball.pos.z < minHeight)
				return 0;

			float worth = std::pow(decay, touches[player.carId]);
			touches[player.carId]++;
			return worth * (state.ball.pos.z - minHeight) / (CommonValues::CEILING_Z - minHeight);
		}
	};

	class PossessionReward : public Reward {
	public:
		virtual float GetReward(const Player& player, const GameState& state, bool isFinal) override {
			float mine = player.pos.Dist(state.ball.pos);
			float nearestOpp = 1e6f;
			for (const auto& other : state.players) {
				if (other.team == player.team)
					continue;
				float d = (other.pos - state.ball.pos).Length();
				if (d < nearestOpp) nearestOpp = d;
			}
			bool closer = mine < nearestOpp;
			return closer ? Closeness(player.pos, state.ball.pos) : -0.1f;
		}
	};

	class SpacingReward : public Reward {
	public:
		virtual float GetReward(const Player& player, const GameState& state, bool isFinal) override {
			float penalty = 0;
			int crowd = 0;
			for (int i = 0; i < state.players.size(); i++) {
				if (state.players[i].carId == player.carId) continue;
				const Player& p = state.players[i];
				if (p.team == player.team && p.pos.Dist2D(player.pos) < NEAR_DISTANCE)
					penalty -= 1.0f - p.pos.Dist2D(player.pos) / NEAR_DISTANCE;
				if (p.pos.Dist(player.pos) < 2000) {
					crowd += 1;
				}
			}
			return penalty - 0.05f * crowd;
		}
	};

	class FlipTouchReward : public Reward {
	public:
		static constexpr int WINDOW = 6;
		int sinceFlip = 100;

		virtual void Reset(const GameState& initialState) override { sinceFlip = 100; }

		virtual float GetReward(const Player& player, const GameState& state, bool isFinal) override {
			if (!player.prev) return 0;
			if (player.hasFlipped && !player.prev->hasFlipped)
				sinceFlip = 0;
			else
				sinceFlip++;
			if (player.ballTouchedStep && sinceFlip <= WINDOW) {
				Vec change = state.ball.vel - state.prev->ball.vel;
				return RS_MIN(1.f, change.Length() / RLGC::Math::KPHToVel(100));
			}
			return 0;
		}
	};

	class DefendReward : public Reward {
	public:
		virtual float GetReward(const Player& player, const GameState& state, bool isFinal) override {
			Vec ownGoal = (player.team == Team::BLUE) ? CommonValues::BLUE_GOAL_CENTER : CommonValues::ORANGE_GOAL_CENTER;
			bool danger = player.team == Team::BLUE ? state.ball.pos.y < -HALF_FIELD : state.ball.pos.y > HALF_FIELD;
			Vec toGoal = ownGoal - player.pos;
			Vec toBall = state.ball.pos - player.pos;
			float between = -toGoal.Normalized().Dot(toBall.Normalized());
			if (danger) between *= 2;
			return between * 0.5f + player.rotMat.forward.Dot(toBall.Normalized()) * (1 / 4.f);
		}
	};

	class GoalSpeedReward : public Reward {
	public:
		virtual float GetReward(const Player& player, const GameState& state, bool isFinal) override {
			if (!state.goalScored) return 0;
			bool scored = player.team != RS_TEAM_FROM_Y(state.ball.pos.y);
			if (scored) {
				return 1.0f + state.prev->ball.vel.Length() / CommonValues::BALL_MAX_SPEED;
			} else {
				return -1;
			}
		}
	};

	class LastTouchAirReward : public Reward {
	public:
		virtual float GetReward(const Player& player, const GameState& state, bool isFinal) override {
			float height = player.pos[2];
			return (state.lastTouchCarID == player.carId && height > 100) ? sqrtf(height / 2044) * (float)player.HasFlipOrJump() : 0;
		}
	};

	class ClosestToBallReward : public Reward {
	public:
		virtual float GetReward(const Player& player, const GameState& state, bool isFinal) override {
			std::vector<float> theirs;
			for (const Player& other : state.players)
				if (other.team != player.team)
					theirs.push_back((other.pos - state.ball.pos).Length());
			if (theirs.empty()) return 0;
			float mine = (player.pos - state.ball.pos).Length();
			float best = *std::min_element(theirs.begin(), theirs.end());
			return mine < best ? 1.f : -(mine - best) / *std::max_element(theirs.begin(), theirs.end());
		}
	};

	class ChaseOpponentReward : public Reward {
	public:
		virtual float GetReward(const Player& player, const GameState& state, bool isFinal) override {
			const Player* rival = nullptr;
			for (auto& other : state.players) {
				if (other.team != player.team) {
					rival = &other;
					break;
				}
			}
			if (!rival) return 0;
			return (rival->pos - player.pos).Normalized().Dot(player.vel / CommonValues::CAR_MAX_SPEED);
		}
	};
}
