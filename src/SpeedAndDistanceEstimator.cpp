#include "SpeedAndDistanceEstimator.hpp"

#include "BBoxUtils.hpp"

void SpeedAndDistanceEstimator::update(std::vector<Track>& players, double fps) {
    const double frameRate = fps > 0.0 ? fps : 24.0;

    for (auto& player : players) {
        player.distanceM = distanceById_[player.id];
        if (!player.hasField) {
            player.speedKmh = 0.0f;
            continue;
        }

        auto it = lastFieldById_.find(player.id);
        if (it != lastFieldById_.end()) {
            const double distance = BBoxUtils::measureDistance(player.fieldPos, it->second);
            const double speedMps = distance * frameRate;
            if (speedMps <= maxPlausibleSpeedMps_) {
                distanceById_[player.id] += static_cast<float>(distance);
                player.speedKmh = static_cast<float>(speedMps * 3.6);
                player.distanceM = distanceById_[player.id];
            } else {
                player.speedKmh = 0.0f;
            }
        }

        lastFieldById_[player.id] = player.fieldPos;
    }
}
