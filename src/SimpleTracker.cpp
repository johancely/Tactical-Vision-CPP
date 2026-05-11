#include "SimpleTracker.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_set>

namespace {

cv::Point2f center(const cv::Rect& box) {
    return cv::Point2f(box.x + box.width / 2.0f, box.y + box.height / 2.0f);
}

cv::Point2f foot(const cv::Rect& box) {
    return cv::Point2f(box.x + box.width / 2.0f, static_cast<float>(box.y + box.height));
}

}  // namespace

std::vector<Track> SimpleTracker::update(const std::vector<Detection>& detections, double) {
    std::unordered_set<int> matchedTracks;
    std::unordered_set<int> matchedDetections;

    for (size_t i = 0; i < detections.size(); ++i) {
        const cv::Point2f detCenter = center(detections[i].bbox);
        int bestId = -1;
        float bestDistance = std::numeric_limits<float>::max();
        for (auto& entry : tracks_) {
            if (matchedTracks.count(entry.first)) continue;
            const float d = static_cast<float>(cv::norm(center(entry.second.track.bbox) - detCenter));
            if (d < bestDistance) {
                bestDistance = d;
                bestId = entry.first;
            }
        }
        if (bestId != -1 && bestDistance < 70.0f) {
            auto& state = tracks_[bestId];
            state.track.bbox = detections[i].bbox;
            state.track.imageFoot = foot(detections[i].bbox);
            state.track.age++;
            state.missed = 0;
            matchedTracks.insert(bestId);
            matchedDetections.insert(static_cast<int>(i));
        }
    }

    for (size_t i = 0; i < detections.size(); ++i) {
        if (matchedDetections.count(static_cast<int>(i))) continue;
        State state;
        state.track.id = nextId_++;
        state.track.bbox = detections[i].bbox;
        state.track.imageFoot = foot(detections[i].bbox);
        state.track.age = 1;
        tracks_[state.track.id] = state;
    }

    std::vector<int> removeIds;
    for (auto& entry : tracks_) {
        if (!matchedTracks.count(entry.first) && entry.second.track.age > 1) {
            entry.second.missed++;
        }
        if (entry.second.missed > 12) removeIds.push_back(entry.first);
    }
    for (int id : removeIds) tracks_.erase(id);

    std::vector<Track> out;
    out.reserve(tracks_.size());
    for (auto& entry : tracks_) {
        if (entry.second.missed == 0) out.push_back(entry.second.track);
    }
    std::sort(out.begin(), out.end(), [](const Track& a, const Track& b) { return a.id < b.id; });
    return out;
}
