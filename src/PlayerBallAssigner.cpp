#include "PlayerBallAssigner.hpp"

#include "BBoxUtils.hpp"

#include <algorithm>
#include <limits>

int PlayerBallAssigner::assignBallToPlayer(const std::vector<Track>& players, const cv::Rect& ballBBox) const {
    if (ballBBox.area() <= 0) return -1;

    const cv::Point2f ballCenter = BBoxUtils::getCenterOfBBox(ballBBox);
    struct Candidate {
        int playerId = -1;
        double footDistance = std::numeric_limits<double>::max();
        bool inFootZone = false;
    };

    std::vector<Candidate> candidates;
    candidates.reserve(players.size());

    for (const auto& player : players) {
        // Possession is anchored on the tracked foot point, not on the bbox corners.
        // That keeps the rule closer to where the ball actually interacts with a player.
        const cv::Point2f footPoint = player.imageFoot;
        const double distance = BBoxUtils::measureDistance(footPoint, ballCenter);

        const bool insideBox = player.bbox.contains(cv::Point(static_cast<int>(ballCenter.x),
                                                              static_cast<int>(ballCenter.y)));
        const float footBandTop = static_cast<float>(player.bbox.y) + static_cast<float>(player.bbox.height) * 0.68f;
        const float lateralTolerance = std::max(14.0f, static_cast<float>(player.bbox.width) * 0.70f);
        const float verticalTolerance = std::max(18.0f, static_cast<float>(player.bbox.height) * 0.20f);
        const bool nearFootAnchor =
            std::abs(ballCenter.x - footPoint.x) <= lateralTolerance &&
            std::abs(ballCenter.y - footPoint.y) <= verticalTolerance;
        const bool inFootZone = insideBox ? (ballCenter.y >= footBandTop) : nearFootAnchor;

        if (distance < maxPlayerBallDistancePx_) {
            candidates.push_back(Candidate{player.id, distance, inFootZone});
        }
    }

    if (candidates.empty()) return -1;

    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        return a.footDistance < b.footDistance;
    });

    const Candidate& best = candidates.front();
    if (!best.inFootZone) return -1;
    if (best.footDistance > 52.0) return -1;

    if (candidates.size() > 1) {
        // When two players are almost equally close, we prefer "no owner" over a
        // fake possession flip. The caller can smooth ownership across frames later.
        const Candidate& second = candidates[1];
        if (second.footDistance - best.footDistance < 10.0) return -1;
        if (best.footDistance / std::max(1.0, second.footDistance) > 0.82) return -1;
    }

    return best.playerId;
}
