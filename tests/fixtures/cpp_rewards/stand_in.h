// A small stand-in for the types GigaLearn's rewards use (same names, NitroLearn's own code), and a program that
// pays every reward of MyRewards.h on recorded games: for the tests of nitro.reward_reader.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <vector>
using std::uint32_t;
#define RS_MAX(a, b) (((a) > (b)) ? (a) : (b))
#define RS_MIN(a, b) (((a) < (b)) ? (a) : (b))
#define RS_CLAMP(v, lo, hi) RS_MIN(RS_MAX(v, lo), hi)
#define RS_TEAM_FROM_Y(y) ((y) < 0 ? Team::BLUE : Team::ORANGE)
enum class Team { BLUE = 0, ORANGE = 1 };
struct Vec {
	float x = 0, y = 0, z = 0;
	constexpr Vec() {}
	constexpr Vec(float x, float y, float z) : x(x), y(y), z(z) {}
	float operator[](int i) const { return i == 0 ? x : i == 1 ? y : z; }
	Vec operator+(const Vec& o) const { return {x + o.x, y + o.y, z + o.z}; }
	Vec operator-(const Vec& o) const { return {x - o.x, y - o.y, z - o.z}; }
	Vec operator*(float s) const { return {x * s, y * s, z * s}; }
	Vec operator/(float s) const { return {x / s, y / s, z / s}; }
	float Dot(const Vec& o) const { return x * o.x + y * o.y + z * o.z; }
	float Length() const { return std::sqrt(Dot(*this)); }
	float Dist(const Vec& o) const { return (*this - o).Length(); }
	float Dist2D(const Vec& o) const { return std::hypot(x - o.x, y - o.y); }
	Vec Normalized() const { float l = Length(); return l > 0 ? *this / l : Vec(); }
};
namespace RLGC {
	struct RotMat { Vec forward, right, up; };
	struct Body { Vec pos, vel, angVel; };
	struct Player : Body {
		RotMat rotMat;
		Player* prev = nullptr;
		uint32_t carId = 0;
		Team team = Team::BLUE;
		bool ballTouchedStep = false, isOnGround = false, hasFlipped = false, flip = false;
		float boost = 0;
		bool HasFlipOrJump() const { return flip; }
	};
	struct GameState {
		GameState* prev = nullptr;
		bool goalScored = false;
		int lastTouchCarID = -1;
		std::vector<Player> players;
		Body ball;
	};
	namespace Math { constexpr float KPHToVel(float kph) { return kph * (250.f / 9); } }
	namespace CommonValues {
		constexpr float BACK_WALL_Y = 5120, CEILING_Z = 2044, BALL_MAX_SPEED = 6000, CAR_MAX_SPEED = 2300;
		constexpr Vec ORANGE_GOAL_CENTER = Vec(0, 5120, 642.775f / 2), BLUE_GOAL_CENTER = Vec(0, -5120, 642.775f / 2);
	}
	struct Reward {
		virtual void Reset(const GameState&) {}
		virtual float GetReward(const Player&, const GameState&, bool) { return 0; }
		virtual ~Reward() {}
	};
}
