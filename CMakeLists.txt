cmake_minimum_required(VERSION 3.16)

project(football_player_analysis_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED)

add_executable(football_player_analysis_cpp
    main.cpp
    src/BallLocator.cpp
    src/CameraMovementEstimator.cpp
    src/DetectionFilters.cpp
    src/HeatmapAccumulator.cpp
    src/MatchVideoRenderer.cpp
    src/MetricsExporter.cpp
    src/PlayerBallAssigner.cpp
    src/RefereeValidator.cpp
    src/SimpleTracker.cpp
    src/SpeedAndDistanceEstimator.cpp
    src/TeamColorAssigner.cpp
    src/TeamTacticalAnalyzer.cpp
    src/ViewTransformer.cpp
    src/YoloOnnxDetector.cpp
)

target_include_directories(football_player_analysis_cpp PRIVATE include)
target_link_libraries(football_player_analysis_cpp PRIVATE ${OpenCV_LIBS})

if (MSVC)
    target_compile_options(football_player_analysis_cpp PRIVATE /W4 /permissive-)
else()
    target_compile_options(football_player_analysis_cpp PRIVATE -Wall -Wextra -Wpedantic)
endif()

set_target_properties(football_player_analysis_cpp PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/bin"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG "${CMAKE_CURRENT_SOURCE_DIR}/bin"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}/bin"
)

if (WIN32 AND CMAKE_VERSION VERSION_GREATER_EQUAL "3.21")
    add_custom_command(TARGET football_player_analysis_cpp POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_RUNTIME_DLLS:football_player_analysis_cpp>
            "$<TARGET_FILE_DIR:football_player_analysis_cpp>"
        COMMAND_EXPAND_LISTS
    )
endif()

enable_testing()

add_executable(football_player_analysis_cpp_tests
    tests/test_detection_filters.cpp
    src/DetectionFilters.cpp
    src/PlayerBallAssigner.cpp
    src/RefereeValidator.cpp
    src/TeamColorAssigner.cpp
)

target_include_directories(football_player_analysis_cpp_tests PRIVATE include)
target_link_libraries(football_player_analysis_cpp_tests PRIVATE ${OpenCV_LIBS})

add_test(NAME football_player_analysis_cpp_tests COMMAND football_player_analysis_cpp_tests)
