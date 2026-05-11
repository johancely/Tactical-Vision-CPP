#include "MetricsExporter.hpp"

bool MetricsExporter::open(const std::string& path) {
    file_.open(path, std::ios::out | std::ios::trunc);
    if (!file_.is_open()) return false;
    file_ << "frame,timestamp_sec,team_a_count,team_b_count,referee_count,possession_team,possession_owner,"
          << "possession_pct_a,possession_pct_b,referee_false_candidates_count,referee_confidence,"
          << "ball_visible,ball_stable,ball_confidence_label,ball_false_candidates_count,ball_x,ball_y,"
          << "valid_field_points,team_a_def_third,team_a_mid_third,team_a_att_third,"
          << "team_b_def_third,team_b_mid_third,team_b_att_third,"
          << "team_a_left_lane,team_a_center_lane,team_a_right_lane,"
          << "team_b_left_lane,team_b_center_lane,team_b_right_lane,"
          << "team_a_block,team_b_block,team_a_width_m,team_a_length_m,"
          << "team_b_width_m,team_b_length_m,"
          << "team_a_heat_peak_row,team_a_heat_peak_col,team_b_heat_peak_row,team_b_heat_peak_col,"
          << "team_a_heat_density,team_b_heat_density,"
          << "attacking_team_probable,defending_team_probable,"
          << "player_id,player_team,x_image,y_image,x_field,y_field,speed_kmh,distance_m\n";
    return true;
}

void MetricsExporter::write(const FrameMetrics& metrics, const std::vector<Track>& players) {
    if (!file_.is_open()) return;
    if (players.empty()) {
        file_ << metrics.frame << "," << metrics.timestampSec << ","
              << metrics.teamACount << "," << metrics.teamBCount << "," << metrics.refereeCount << ","
              << metrics.possession.team << "," << metrics.possession.ownerId << ","
              << metrics.possession.pctA << "," << metrics.possession.pctB << ","
              << metrics.refereeFalseCandidatesCount << "," << metrics.refereeConfidence << ","
              << (metrics.ball.visible ? 1 : 0) << "," << (metrics.ball.stable ? 1 : 0) << ","
              << metrics.ball.confidenceLabel << "," << metrics.ball.falseCandidatesCount << ","
              << metrics.ball.imagePos.x << "," << metrics.ball.imagePos.y << ","
              << metrics.validFieldPoints << ","
              << metrics.teamADefThird << "," << metrics.teamAMidThird << "," << metrics.teamAAttThird << ","
              << metrics.teamBDefThird << "," << metrics.teamBMidThird << "," << metrics.teamBAttThird << ","
              << metrics.teamALeftLane << "," << metrics.teamACenterLane << "," << metrics.teamARightLane << ","
              << metrics.teamBLeftLane << "," << metrics.teamBCenterLane << "," << metrics.teamBRightLane << ","
              << metrics.teamABlockHeight << "," << metrics.teamBBlockHeight << ","
              << metrics.teamAWidthM << "," << metrics.teamALengthM << ","
              << metrics.teamBWidthM << "," << metrics.teamBLengthM << ","
              << metrics.teamAHeatPeakRow << "," << metrics.teamAHeatPeakCol << ","
              << metrics.teamBHeatPeakRow << "," << metrics.teamBHeatPeakCol << ","
              << metrics.teamAHeatDensity << "," << metrics.teamBHeatDensity << ","
              << metrics.attackingTeamProbable << "," << metrics.defendingTeamProbable << ","
              << -1 << "," << -1 << ","
              << -1 << "," << -1 << ","
              << -1 << "," << -1 << ","
              << 0 << "," << 0 << "\n";
        return;
    }

    for (const auto& p : players) {
        file_ << metrics.frame << "," << metrics.timestampSec << ","
              << metrics.teamACount << "," << metrics.teamBCount << "," << metrics.refereeCount << ","
              << metrics.possession.team << "," << metrics.possession.ownerId << ","
              << metrics.possession.pctA << "," << metrics.possession.pctB << ","
              << metrics.refereeFalseCandidatesCount << "," << metrics.refereeConfidence << ","
              << (metrics.ball.visible ? 1 : 0) << "," << (metrics.ball.stable ? 1 : 0) << ","
              << metrics.ball.confidenceLabel << "," << metrics.ball.falseCandidatesCount << ","
              << metrics.ball.imagePos.x << "," << metrics.ball.imagePos.y << ","
              << metrics.validFieldPoints << ","
              << metrics.teamADefThird << "," << metrics.teamAMidThird << "," << metrics.teamAAttThird << ","
              << metrics.teamBDefThird << "," << metrics.teamBMidThird << "," << metrics.teamBAttThird << ","
              << metrics.teamALeftLane << "," << metrics.teamACenterLane << "," << metrics.teamARightLane << ","
              << metrics.teamBLeftLane << "," << metrics.teamBCenterLane << "," << metrics.teamBRightLane << ","
              << metrics.teamABlockHeight << "," << metrics.teamBBlockHeight << ","
              << metrics.teamAWidthM << "," << metrics.teamALengthM << ","
              << metrics.teamBWidthM << "," << metrics.teamBLengthM << ","
              << metrics.teamAHeatPeakRow << "," << metrics.teamAHeatPeakCol << ","
              << metrics.teamBHeatPeakRow << "," << metrics.teamBHeatPeakCol << ","
              << metrics.teamAHeatDensity << "," << metrics.teamBHeatDensity << ","
              << metrics.attackingTeamProbable << "," << metrics.defendingTeamProbable << ","
              << p.id << "," << p.team << ","
              << p.imageFoot.x << "," << p.imageFoot.y << ","
              << p.fieldPos.x << "," << p.fieldPos.y << ","
              << p.speedKmh << "," << p.distanceM << "\n";
    }
}

void MetricsExporter::close() {
    if (file_.is_open()) file_.close();
}
