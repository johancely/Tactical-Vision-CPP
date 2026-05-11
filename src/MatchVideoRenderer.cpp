#include "MatchVideoRenderer.hpp"

#include <algorithm>
#include <cmath>

namespace {

cv::Point footPoint(const cv::Rect& bbox) {
    return cv::Point(bbox.x + bbox.width / 2, bbox.y + bbox.height);
}

cv::Point centerPoint(const cv::Rect& bbox) {
    return cv::Point(bbox.x + bbox.width / 2, bbox.y + bbox.height / 2);
}

cv::Point mapField(const cv::Point2f& field, const cv::Rect& rect) {
    const float x = rect.x + std::clamp(field.x / 105.0f, 0.0f, 1.0f) * rect.width;
    const float y = rect.y + std::clamp(field.y / 68.0f, 0.0f, 1.0f) * rect.height;
    return cv::Point(static_cast<int>(std::round(x)), static_cast<int>(std::round(y)));
}

void putReadableText(cv::Mat& frame,
                     const std::string& text,
                     const cv::Point& origin,
                     double scale,
                     const cv::Scalar& color,
                     int thickness = 1) {
    cv::putText(frame, text, origin, cv::FONT_HERSHEY_SIMPLEX, scale, cv::Scalar(255, 255, 255),
                thickness + 2, cv::LINE_AA);
    cv::putText(frame, text, origin, cv::FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv::LINE_AA);
}

}  // namespace

void MatchVideoRenderer::render(cv::Mat& frame,
                                const std::vector<Track>& players,
                                const std::vector<Track>& referees,
                                const BallState& ball,
                                const FrameMetrics& metrics,
                                const std::vector<cv::Scalar>& teamColors,
                                const HeatmapSnapshot& heatmap) const {
    for (const auto& player : players) {
        const int colorIndex = player.team == 1 ? 1 : 0;
        const cv::Scalar color = player.team >= 0 ? teamColors[colorIndex] : cv::Scalar(0, 255, 255);
        drawPlayer(frame, player, color, metrics.possession.ownerId == player.id);
    }
    for (const auto& referee : referees) {
        drawPlayer(frame, referee, cv::Scalar(0, 255, 255), false);
    }
    // Rendering stays conservative: if a tactical element is not trustworthy, it is
    // better to hide it than to make the demo look falsely precise.
    drawBall(frame, ball);
    drawMiniMap(frame, players, referees, ball, teamColors, heatmap);
    drawPanel(frame, metrics);
}

void MatchVideoRenderer::drawPlayer(cv::Mat& frame, const Track& player, const cv::Scalar& color, bool hasBall) const {
    const cv::Point foot = footPoint(player.bbox);
    const int width = std::max(10, player.bbox.width / 2);
    cv::ellipse(frame, foot, cv::Size(width, std::max(5, width / 3)), 0, -45, 235, cv::Scalar(20, 20, 20), 4, cv::LINE_AA);
    cv::ellipse(frame, foot, cv::Size(width, std::max(5, width / 3)), 0, -45, 235, color, 2, cv::LINE_AA);

    const bool isReferee = player.team < 0;
    if (!isReferee) {
        cv::Rect label(foot.x - 18, foot.y + 8, 36, 20);
        label &= cv::Rect(0, 0, frame.cols, frame.rows);
        if (label.area() > 0) {
            cv::rectangle(frame, label, cv::Scalar(25, 25, 25), cv::FILLED);
            cv::putText(frame, std::to_string(player.id), cv::Point(label.x + 7, label.y + 15),
                        cv::FONT_HERSHEY_SIMPLEX, 0.48, cv::Scalar(245, 245, 245), 1, cv::LINE_AA);
        }
    }

    if (hasBall) {
        std::vector<cv::Point> triangle{
            cv::Point(foot.x, player.bbox.y - 4),
            cv::Point(foot.x - 10, player.bbox.y - 24),
            cv::Point(foot.x + 10, player.bbox.y - 24)
        };
        cv::fillConvexPoly(frame, triangle, cv::Scalar(0, 0, 255), cv::LINE_AA);
        cv::polylines(frame, triangle, true, cv::Scalar(0, 0, 0), 2, cv::LINE_AA);
    }
}

void MatchVideoRenderer::drawBall(cv::Mat& frame, const BallState& ball) const {
    if (!ball.visible) return;
    if (!ball.stable) return;
    if (!(ball.confidenceLabel == "HIGH" || ball.confidenceLabel == "MEDIUM")) return;
    cv::Point c = centerPoint(ball.bbox);
    cv::circle(frame, c, 4, cv::Scalar(0, 165, 255), cv::FILLED, cv::LINE_AA);
    cv::circle(frame, c, 8, cv::Scalar(0, 255, 255), 2, cv::LINE_AA);
    cv::circle(frame, c, 10, cv::Scalar(20, 20, 20), 1, cv::LINE_AA);
}

void MatchVideoRenderer::drawPanel(cv::Mat& frame, const FrameMetrics& metrics) const {
    cv::Rect panel(frame.cols - 430, 24, 390, 178);
    cv::Mat overlay = frame.clone();
    cv::rectangle(overlay, panel, cv::Scalar(245, 245, 245), cv::FILLED);
    cv::addWeighted(overlay, 0.78, frame, 0.22, 0.0, frame);
    cv::rectangle(frame, panel, cv::Scalar(30, 30, 30), 2);

    const int barX = panel.x + 18;
    const int barY = panel.y + 56;
    const int barW = panel.width - 36;
    const int aW = static_cast<int>(std::round(std::clamp(metrics.possession.pctA, 0.0f, 100.0f) / 100.0f * barW));

    putReadableText(frame, "ANALISIS TACTICO", cv::Point(panel.x + 18, panel.y + 30),
                    0.68, cv::Scalar(20, 20, 20), 2);
    putReadableText(frame, "Vision clasica + tracking", cv::Point(panel.x + 18, panel.y + 48),
                    0.42, cv::Scalar(80, 80, 80), 1);

    cv::rectangle(frame, cv::Rect(barX, barY, barW, 16), cv::Scalar(232, 232, 232), cv::FILLED);
    cv::rectangle(frame, cv::Rect(barX, barY, aW, 16), cv::Scalar(48, 80, 220), cv::FILLED);
    cv::rectangle(frame, cv::Rect(barX + aW, barY, barW - aW, 16), cv::Scalar(45, 45, 45), cv::FILLED);
    cv::rectangle(frame, cv::Rect(barX, barY, barW, 16), cv::Scalar(25, 25, 25), 1);

    putReadableText(frame, cv::format("Jugadores  A: %d   B: %d", metrics.teamACount, metrics.teamBCount),
                    cv::Point(barX, panel.y + 94), 0.48, cv::Scalar(20, 20, 20), 1);
    putReadableText(frame, cv::format("Control    A: %.0f%%   B: %.0f%%", metrics.possession.pctA, metrics.possession.pctB),
                    cv::Point(barX, panel.y + 114), 0.48, cv::Scalar(20, 20, 20), 1);
    putReadableText(frame, cv::format("Arbitros confirmados: %d", metrics.refereeCount),
                    cv::Point(barX, panel.y + 132), 0.48, cv::Scalar(20, 20, 20), 1);

    const std::string possession = metrics.possession.team == 0 ? "Posesion: Equipo A" :
        (metrics.possession.team == 1 ? "Posesion: Equipo B" : "Posesion: sin asignar");
    const std::string ballStatus =
        (metrics.ball.stable &&
         (metrics.ball.confidenceLabel == "HIGH" || metrics.ball.confidenceLabel == "MEDIUM")) ? "Balon: detectado" :
        (metrics.ball.visible ? "Balon: no confiable" : "Balon: no detectado");
    putReadableText(frame, possession, cv::Point(barX, panel.y + 150), 0.50, cv::Scalar(10, 110, 35), 2);
    putReadableText(frame, ballStatus, cv::Point(barX, panel.y + 168), 0.46, cv::Scalar(25, 25, 25), 1);
}

void MatchVideoRenderer::drawMiniMap(cv::Mat& frame,
                                     const std::vector<Track>& players,
                                     const std::vector<Track>& referees,
                                     const BallState& ball,
                                     const std::vector<cv::Scalar>& teamColors,
                                     const HeatmapSnapshot& heatmap) const {
    cv::Rect panel(24, 24, 265, 165);
    cv::Mat overlay = frame.clone();
    cv::rectangle(overlay, panel, cv::Scalar(35, 72, 42), cv::FILLED);
    cv::addWeighted(overlay, 0.76, frame, 0.24, 0.0, frame);
    cv::rectangle(frame, panel, cv::Scalar(235, 235, 235), 1);

    cv::Rect field(panel.x + 12, panel.y + 14, panel.width - 24, panel.height - 28);
    cv::rectangle(frame, field, cv::Scalar(245, 245, 245), 1);

    if (heatmap.rows > 0 && heatmap.cols > 0 &&
        !heatmap.teamA.empty() && !heatmap.teamB.empty()) {
        cv::Mat fieldRoi = frame(field);
        cv::Mat heatOverlay = fieldRoi.clone();
        bool hasHeat = false;
        const float cellW = static_cast<float>(field.width) / static_cast<float>(heatmap.cols);
        const float cellH = static_cast<float>(field.height) / static_cast<float>(heatmap.rows);

        for (int r = 0; r < heatmap.rows; ++r) {
            for (int c = 0; c < heatmap.cols; ++c) {
                const float a = heatmap.teamA.at<float>(r, c);
                const float b = heatmap.teamB.at<float>(r, c);
                const float v = std::max(a, b);
                if (v < 0.05f) continue;
                hasHeat = true;
                const cv::Scalar base = a >= b ? cv::Scalar(215, 90, 60) : cv::Scalar(70, 90, 220);
                const cv::Scalar color(base[0] * v, base[1] * v, base[2] * v);
                const int x0 = static_cast<int>(std::round(c * cellW));
                const int y0 = static_cast<int>(std::round(r * cellH));
                const int x1 = static_cast<int>(std::round((c + 1) * cellW));
                const int y1 = static_cast<int>(std::round((r + 1) * cellH));
                cv::Rect cellRect(x0, y0, std::max(1, x1 - x0), std::max(1, y1 - y0));
                cellRect &= cv::Rect(0, 0, field.width, field.height);
                if (cellRect.area() > 0) {
                    cv::rectangle(heatOverlay, cellRect, color, cv::FILLED);
                }
            }
        }
        if (hasHeat) {
            cv::addWeighted(heatOverlay, 0.38, fieldRoi, 0.62, 0.0, fieldRoi);
        }
    }

    cv::line(frame, cv::Point(field.x + field.width / 2, field.y),
             cv::Point(field.x + field.width / 2, field.y + field.height), cv::Scalar(245, 245, 245), 1);
    cv::circle(frame, cv::Point(field.x + field.width / 2, field.y + field.height / 2), 18, cv::Scalar(245, 245, 245), 1);

    for (const auto& player : players) {
        if (!player.hasField || player.team < 0) continue;
        cv::Point p = mapField(player.fieldPos, field);
        cv::Scalar color = player.team == 1 ? teamColors[1] : teamColors[0];
        cv::circle(frame, p, 5, color, cv::FILLED, cv::LINE_AA);
        cv::circle(frame, p, 6, cv::Scalar(250, 250, 250), 1, cv::LINE_AA);
    }
    for (const auto& referee : referees) {
        if (!referee.hasField) continue;
        cv::Point p = mapField(referee.fieldPos, field);
        cv::circle(frame, p, 4, cv::Scalar(0, 255, 255), cv::FILLED, cv::LINE_AA);
        cv::circle(frame, p, 5, cv::Scalar(250, 250, 250), 1, cv::LINE_AA);
    }
    if (ball.visible && ball.stable && ball.hasField &&
        (ball.confidenceLabel == "HIGH" || ball.confidenceLabel == "MEDIUM")) {
        cv::circle(frame, mapField(ball.fieldPos, field), 5, cv::Scalar(0, 180, 255), cv::FILLED, cv::LINE_AA);
    }
}
