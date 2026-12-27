// Reads games from its input (see tests/cpp_rewards.py) and writes what each reward pays each car at each step.
#include "stand_in.h"
#include <algorithm>
#include "MyRewards.h"
using namespace RLGC;
static bool read(float* to, size_t n) { return std::fread(to, sizeof(float), n, stdin) == n; }
static Vec vec(const float* f) { return {f[0], f[1], f[2]}; }
int main() {
	float head[2];  // cars, steps
	if (!read(head, 2)) return 1;
	const int cars = (int)head[0], steps = (int)head[1];
	auto make = [] {
		std::vector<std::unique_ptr<Reward>> all;
		all.emplace_back(new SpeedTowardBallReward()); all.emplace_back(new AerialTouchReward());
		all.emplace_back(new PossessionReward()); all.emplace_back(new SpacingReward());
		all.emplace_back(new FlipTouchReward()); all.emplace_back(new DefendReward());
		all.emplace_back(new GoalSpeedReward()); all.emplace_back(new LastTouchAirReward());
		all.emplace_back(new ClosestToBallReward()); all.emplace_back(new ChaseOpponentReward());
		return all;
	};
	auto state = [&](GameState& s) {
		float ball[11];
		if (!read(ball, 11)) return false;
		s.ball.pos = vec(ball); s.ball.vel = vec(ball + 3); s.goalScored = ball[9] != 0; s.lastTouchCarID = (int)ball[10];
		s.players.assign(cars, {});
		for (int c = 0; c < cars; c++) {
			float f[14];
			if (!read(f, 14)) return false;
			Player& p = s.players[c];
			p.pos = vec(f); p.vel = vec(f + 3); p.rotMat.forward = vec(f + 6);
			p.team = f[9] > 0 ? Team::BLUE : Team::ORANGE; p.carId = c + 1;
			p.ballTouchedStep = f[10] != 0; p.isOnGround = f[11] != 0; p.hasFlipped = f[12] != 0; p.flip = f[13] != 0;
		}
		return true;
	};
	std::vector<std::vector<std::unique_ptr<Reward>>> copies;  // one of each for every car, as the formula has
	for (int step = 0; step < steps; step++) {
		float fresh;
		GameState before, now;
		if (!read(&fresh, 1) || !state(before) || !state(now)) return 2;
		now.prev = &before;
		for (int c = 0; c < cars; c++) now.players[c].prev = &before.players[c];
		if (fresh != 0) {
			copies.clear();
			for (int c = 0; c < cars; c++) { copies.push_back(make()); for (auto& r : copies[c]) r->Reset(before); }
		}
		for (size_t r = 0; r < copies[0].size(); r++)
			for (int c = 0; c < cars; c++) {
				float paid = copies[c][r]->GetReward(now.players[c], now, false);
				std::fwrite(&paid, sizeof(float), 1, stdout);
			}
	}
}
