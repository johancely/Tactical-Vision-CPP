Set-Location $PSScriptRoot

$exe = Join-Path $PSScriptRoot "bin\\football_player_analysis_cpp.exe"
if (!(Test-Path $exe)) {
    $exe = Join-Path $PSScriptRoot "bin\\Release\\football_player_analysis_cpp.exe"
}
if (!(Test-Path $exe)) {
    Write-Error "No existe $exe. Compila primero: cmake -S . -B build -DOpenCV_DIR=C:\\opencv\\build\\x64\\vc16\\lib; cmake --build build --config Release"
    exit 1
}

& $exe `
  --input input\\input.mp4 `
  --output output\\output.avi `
  --yolo-model models\\yolov8n.onnx `
  --yolo-conf-threshold 0.08 `
  --homography-file calibration\\homography.yml `
  --csv output\\data.csv
