#include "DetectionFilters.hpp"
#include "PlayerBallAssigner.hpp"
#include "RefereeValidator.hpp"

#include <opencv2/opencv.hpp>

#include <cmath>
#include <iostream>
#include <vector>

namespace {

bool approx(float a, float b, float eps = 1e-3f) {
    return std::fabs(a - b) <= eps;
}

int expect(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "[FAIL] " << message << std::endl;
        return 1;
    }
    return 0;
}

}  // namespace

int main() {
    int failures = 0;

    {
        const cv::Rect a(10, 10, 20, 20);
        const cv::Rect b(10, 10, 20, 20);
        failures += expect(approx(computeIoU(a, b), 1.0f), "IoU should be 1.0 for identical boxes");
    }

    {
        const std::vector<cv::Rect> boxes{
            cv::Rect(10, 10, 30, 30),
            cv::Rect(12, 12, 30, 30),
            cv::Rect(100, 100, 20, 20)
        };
        const std::vector<float> scores{0.90f, 0.80f, 0.70f};
        const std::vector<int> keep = applyNms(boxes, scores, 0.45f);
        failures += expect(keep.size() == 2, "NMS should suppress heavily overlapping duplicate");
        failures += expect(keep[0] == 0, "NMS should keep highest score first");
    }

    {
        const float tallHuman = RefereeValidator::geometryScore(cv::Rect(20, 20, 18, 54));
        const float wideBlob = RefereeValidator::geometryScore(cv::Rect(20, 20, 54, 18));
        failures += expect(tallHuman > wideBlob, "Human-like referee box should outscore wide blob");
        failures += expect(tallHuman > 0.5f, "Human-like referee geometry should score above threshold");
    }

    {
        Track referee;
        referee.bbox = cv::Rect(10, 10, 20, 60);
        Track player;
        player.bbox = cv::Rect(12, 12, 22, 58);
        const float overlapScore = RefereeValidator::nonOverlapScore(referee.bbox, std::vector<Track>{player});
        failures += expect(overlapScore < 0.1f, "Referee overlapping player should have near-zero non-overlap score");
    }

    {
        PlayerBallAssigner assigner;
        Track playerA;
        playerA.id = 1;
        playerA.bbox = cv::Rect(100, 100, 40, 80);
        playerA.imageFoot = cv::Point2f(120.0f, 180.0f);
        Track playerB;
        playerB.id = 2;
        playerB.bbox = cv::Rect(220, 100, 40, 80);
        playerB.imageFoot = cv::Point2f(240.0f, 180.0f);

        const int owner = assigner.assignBallToPlayer({playerA, playerB}, cv::Rect(114, 172, 10, 10));
        failures += expect(owner == 1, "Ball near imageFoot should be assigned to matching player");
    }

    {
        PlayerBallAssigner assigner;
        Track player;
        player.id = 7;
        player.bbox = cv::Rect(100, 100, 40, 80);
        player.imageFoot = cv::Point2f(120.0f, 180.0f);

        const int owner = assigner.assignBallToPlayer({player}, cv::Rect(100, 136, 10, 10));
        failures += expect(owner == -1, "Ball attached to torso area should not be assigned as possession");
    }

    if (failures != 0) {
        return 1;
    }

    std::cout << "[PASS] detection filter tests" << std::endl;
    return 0;
}
