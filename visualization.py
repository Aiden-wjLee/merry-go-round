"""PyQt rendering, video recording and metric export."""

import math
import os
import time

import cv2
import numpy as np
import pandas as pd
from PyQt5.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt5.QtGui import QBrush, QColor, QImage, QPainter, QPen
from PyQt5.QtWidgets import QApplication, QMainWindow, QWidget

from utils import euclidean_distance

VIDEO_OUTPUT_FOLDER = "./Video_MGR"
RESULT_OUTPUT_FOLDER = "./experiment_result/MGR"

# Rendering options. Set both to False for the uncluttered look used in the paper.
SHOW_GOAL_MARKERS = True  # goal disc and the line from each robot to it
SHOW_AVOIDANCE_CIRCLES = True  # the merry-go-round circles themselves


class SimulationWidget(QWidget):
    def __init__(self, simulator):
        super().__init__()
        self.simulator = simulator
        self.setGeometry(
            0, 0, int(self.simulator.sim_width), int(self.simulator.sim_height)
        )
        self.width = self.simulator.sim_width
        self.height = self.simulator.sim_height

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        scale_x = self.simulator.scale
        scale_y = self.simulator.scale

        def scale_point(point):
            return QPointF(point.x() * scale_x, point.y() * scale_y)

        def scale_radius(r):
            return r * (scale_x + scale_y) / 2

        painter.setBrush(QBrush(QColor(200, 200, 200)))
        for obs in self.simulator.static_obstacles:
            if obs.type == "rect":
                scaled_rect = QRectF(
                    obs.rect.x() * scale_x,
                    obs.rect.y() * scale_y,
                    obs.rect.width() * scale_x,
                    obs.rect.height() * scale_y,
                )
                painter.drawRect(scaled_rect)
            else:  # circle
                scaled_center = scale_point(obs.center)
                scaled_r = scale_radius(obs.radius)
                painter.drawEllipse(scaled_center, scaled_r, scaled_r)

        if SHOW_AVOIDANCE_CIRCLES:
            for c in self.simulator.avoidance_circles:
                painter.setPen(QPen(Qt.red, 1, Qt.DashLine))
                painter.setBrush(c.color)
                scaled_center = scale_point(c.center)
                scaled_r = scale_radius(c.radius)
                painter.drawEllipse(scaled_center, scaled_r, scaled_r)

        for ag in self.simulator.agents:
            if ag.is_escaping:
                painter.setBrush(QColor(0, 255, 0, 200))
            elif ag.avoidance_circle:
                if ag.avoidance_circle.color is not None:
                    painter.setBrush(ag.avoidance_circle.color)
                else:
                    painter.setBrush(
                        QColor(ag.color.red(), ag.color.green(), ag.color.blue(), 100)
                    )
            else:
                painter.setBrush(Qt.NoBrush)

            scaled_pos = scale_point(ag.position)
            scaled_r = scale_radius(ag.radius)

            painter.setPen(QPen(ag.color, 2))
            painter.drawEllipse(scaled_pos, scaled_r, scaled_r)

            painter.setPen(QPen(Qt.black, 2))
            font = painter.font()
            font.setPointSize(8)
            painter.setFont(font)
            text_rect = QRectF(
                scaled_pos.x() - 20 * scale_x,
                scaled_pos.y() - 10 * scale_y,
                40 * scale_x,
                20 * scale_y,
            )
            painter.drawText(text_rect, Qt.AlignCenter, ag.name)

            heading_vec = QPointF(
                math.cos(ag.heading) * scale_x * 1.5 * ag.radius,
                math.sin(ag.heading) * scale_y * 1.5 * ag.radius,
            )
            painter.drawLine(scaled_pos, scaled_pos + heading_vec)

            if not ag.at_target:
                if SHOW_GOAL_MARKERS:
                    painter.setPen(QPen(ag.color, 2))
                    scaled_target = scale_point(ag.target)
                    painter.drawLine(scaled_pos, scaled_target)
                    painter.setBrush(
                        QColor(ag.color.red(), ag.color.green(), ag.color.blue(), 100)
                    )
                    painter.setPen(Qt.NoPen)
                    painter.drawEllipse(
                        scaled_target, ag.radius * scale_x, ag.radius * scale_y
                    )
            else:
                painter.setBrush(QColor(0, 255, 0, 100))
                painter.drawEllipse(
                    scaled_pos, ag.radius * scale_x, ag.radius * scale_y
                )


class MainWindow(QMainWindow):
    def __init__(self, simulator, dt=0.05, instance_path="instance.yaml"):
        super().__init__()
        self.simulator = simulator
        self.dt = dt  # simulation timestep

        self.sim_widget = SimulationWidget(self.simulator)
        self.setCentralWidget(self.sim_widget)
        self.setGeometry(
            0, 0, int(self.simulator.sim_width), int(self.simulator.sim_height)
        )
        self.setWindowTitle("Unicycle Avoidance Circle Algorithm")

        self.is_recording = True
        self.frame_buffer = []
        self.yaml_name = instance_path.split("/")[-1].replace(".yaml", "")
        self.output_path = f"{VIDEO_OUTPUT_FOLDER}/{self.yaml_name}_simulation.mp4"
        self.fps = 20  # output video FPS

        self.timer = QTimer()
        self.timer.timeout.connect(self.update_simulation)
        self.timer.start(int(self.dt * 1000))

        self.total_frame_count = 0

        self.extra_frames_after_completion = 20
        self.completion_frame_counter = 0
        self.all_agents_at_target = False

        self.computation_times = []
        self.computation_times_max = []
        self.arrival_times = [None] * len(self.simulator.agents)
        self.arrived_robots = [False] * len(self.simulator.agents)

    def keyPressEvent(self, event):
        """Quit the simulation on ESC or Q."""
        if event.key() in (Qt.Key_Escape, Qt.Key_Q):
            self.close()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event):
        """Save the recording before the window closes."""
        self.timer.stop()
        self.save_video()
        event.accept()
        QApplication.quit()

    def capture_frame(self):
        """Capture the current frame as a numpy array."""
        image = QImage(self.sim_widget.size(), QImage.Format_RGB32)
        self.sim_widget.render(image)

        width = image.width()
        height = image.height()
        ptr = image.bits()
        ptr.setsize(height * width * 4)
        arr = np.frombuffer(ptr, np.uint8).reshape((height, width, 4))

        return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)

    def update_simulation(self):
        computation_start = time.time()
        self.simulator.sim_time = self.total_frame_count * self.dt
        self.simulator.update()

        max_computation_time = 0
        for i, ag in enumerate(self.simulator.agents):
            computation_start_agent = time.time()
            ag.update_escape_status()
            v, w = ag.decide_velocity()
            ag.heading += w * self.dt
            new_x = ag.position.x() + v * math.cos(ag.heading) * self.dt
            new_y = ag.position.y() + v * math.sin(ag.heading) * self.dt

            margin = ag.radius
            new_x = max(
                margin,
                min(new_x, self.simulator.sim_width / self.simulator.scale - margin),
            )
            new_y = max(
                margin,
                min(new_y, self.simulator.sim_height / self.simulator.scale - margin),
            )
            ag.position = QPointF(new_x, new_y)

            dist_to_target = euclidean_distance(ag.position, ag.target)
            ag.at_target = dist_to_target <= ag.arrival_threshold

            if ag.at_target and not self.arrived_robots[i]:
                self.arrival_times[i] = self.total_frame_count * self.dt
                self.arrived_robots[i] = True
            elif not ag.at_target:
                self.arrived_robots[i] = False

            computation_time_agent = time.time() - computation_start_agent
            max_computation_time = max(max_computation_time, computation_time_agent)

        self.computation_times.append(time.time() - computation_start)
        self.computation_times_max.append(max_computation_time)

        self.sim_widget.update()

        if self.is_recording:
            self.frame_buffer.append(self.capture_frame())

        elapsed_time = self.total_frame_count * self.dt
        if all(ag.at_target for ag in self.simulator.agents) or elapsed_time > 120:
            if not self.all_agents_at_target:
                print(f"Time to reach all targets: {elapsed_time:.2f}")
                self.save_results()
                self.all_agents_at_target = True

            self.completion_frame_counter += 1
            if self.completion_frame_counter >= self.extra_frames_after_completion:
                self.save_video()
                self.timer.stop()
                QApplication.quit()

        self.total_frame_count += 1

    def save_results(self):
        """Compute the performance metrics and write them to txt and xlsx."""
        os.makedirs(RESULT_OUTPUT_FOLDER, exist_ok=True)
        num_agents = len(self.simulator.agents)
        success = all(self.arrived_robots)
        arrival_rate = sum(self.arrived_robots) / num_agents
        total_arrival_time = sum(t for t in self.arrival_times if t is not None)
        if any(t is not None for t in self.arrival_times):
            makespan = max(t for t in self.arrival_times if t is not None)
        else:
            makespan = -1
        avg_computation_time = sum(self.computation_times) / len(
            self.computation_times
        )
        sum_computation_time_max = sum(self.computation_times_max)

        results = {
            "Success Rate": int(success),
            "Arrival Rate": f"{arrival_rate:.2f} ({sum(self.arrived_robots)}/{num_agents} robots)",
            "Total Arrival Time": f"{total_arrival_time:.2f} seconds",
            "Makespan": f"{makespan:.2f} seconds",
            "Average Computation Time": f"{avg_computation_time:.4f} seconds per iteration",
            "computation_time_max: ": f"{sum_computation_time_max:.4f} seconds",
        }

        result_filename = f"{RESULT_OUTPUT_FOLDER}/results_{self.yaml_name}.txt"
        with open(result_filename, "w") as f:
            f.write(f"Results for {self.yaml_name}\n")
            f.write("-" * 50 + "\n")
            for metric, value in results.items():
                f.write(f"{metric}: {value}\n")
            f.write("-" * 50 + "\n")

            f.write("\nIndividual Robot Arrival Times:\n")
            for i, arrival_time in enumerate(self.arrival_times):
                if arrival_time is not None:
                    f.write(f"Robot {i}: {arrival_time:.2f} seconds\n")
                else:
                    f.write(f"Robot {i}: Did not arrive\n")
        print(f"\nResults have been saved to {result_filename}")

        metrics_df = pd.DataFrame(
            {
                "Metric": [
                    "Success Rate",
                    "Arrival Rate",
                    "Total Arrival Time",
                    "Makespan",
                    "Average Computation Time",
                ],
                "Value": [
                    int(success),
                    f"{arrival_rate:.2f} ({sum(self.arrived_robots)}/{num_agents} robots)",
                    f"{total_arrival_time:.2f} seconds",
                    f"{makespan:.2f} seconds",
                    f"{avg_computation_time:.4f} seconds per iteration",
                ],
            }
        )
        robots_df = pd.DataFrame(
            {
                "Robot": [f"Robot {i}" for i in range(len(self.arrival_times))],
                "Arrival Time": [
                    f"{t:.2f}" if t is not None else "-1" for t in self.arrival_times
                ],
            }
        )

        excel_filename = f"{RESULT_OUTPUT_FOLDER}/results_{self.yaml_name}.xlsx"
        with pd.ExcelWriter(excel_filename) as writer:
            metrics_df.to_excel(writer, sheet_name="Overall Metrics", index=False)
            robots_df.to_excel(
                writer, sheet_name="Individual Robot Times", index=False
            )
        print(f"\nResults have been saved to {excel_filename}")

    def save_video(self):
        """Write the frame buffer out as a video file."""
        if not self.frame_buffer:
            return

        os.makedirs(VIDEO_OUTPUT_FOLDER, exist_ok=True)
        height, width, _ = self.frame_buffer[0].shape
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(self.output_path, fourcc, self.fps, (width, height))
        for frame in self.frame_buffer:
            out.write(frame)
        out.release()
        self.frame_buffer = []  # avoid writing the same frames twice
        print(f"Video saved to {self.output_path}")
