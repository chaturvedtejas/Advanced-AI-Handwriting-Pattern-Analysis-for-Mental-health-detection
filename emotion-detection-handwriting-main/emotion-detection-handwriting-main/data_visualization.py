import os
from pathlib import Path

import matplotlib.pyplot as plt  # type: ignore


def _ensure_dir(path):
    if path:
        Path(path).mkdir(parents=True, exist_ok=True)


def plot_pen_trajectory(df, svc_file, save_path=None, show=False):
    """
    Plot the XY trajectory of the pen. If save_path is provided, save instead of show.
    """
    fig, ax = plt.subplots(figsize=(6, 6))
    if 'pen_down' in df.columns:
        on_paper = df[df['pen_down']]
        in_air = df[~df['pen_down']]
        ax.plot(on_paper['x_pos'], on_paper['y_pos'], label='On paper', c='blue')
        ax.plot(in_air['x_pos'], in_air['y_pos'], label='In air', c='red', alpha=0.5)
        ax.legend()
    else:
        ax.plot(df['x_pos'], df['y_pos'], color='blue')
    ax.set_title(f'Trajectory - {svc_file}')
    ax.set_xlabel('X Position')
    ax.set_ylabel('Y Position')
    ax.set_aspect('equal')
    _ensure_dir(save_path)
    if save_path:
        outfile = Path(save_path) / f"{Path(svc_file).stem}_trajectory.png"
        plt.savefig(outfile, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_velocity_acceleration_histograms(df, svc_file, save_path=None, show=False):
    """
    Plot histograms of velocity and acceleration for a single SVC-derived dataframe.
    """
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))

    axs[0].hist(df['velocity'], bins=50, color='skyblue', edgecolor='black')
    axs[0].set_title('Velocity Distribution')
    axs[0].set_xlabel('Velocity')
    axs[0].set_ylabel('Count')

    axs[1].hist(df['acceleration'], bins=50, color='salmon', edgecolor='black')
    axs[1].set_title('Acceleration Distribution')
    axs[1].set_xlabel('Acceleration')
    axs[1].set_ylabel('Count')

    plt.suptitle(f"Histograms - {svc_file}")
    _ensure_dir(save_path)
    if save_path:
        outfile = Path(save_path) / f"{Path(svc_file).stem}_histograms.png"
        plt.savefig(outfile, bbox_inches="tight")
    if show:
    plt.show()
    else:
        plt.close(fig)


def plot_stroke_length_boxplot(df, svc_file, save_path=None, show=False):
    """
    Boxplot of stroke lengths (number of points per stroke_id).
    """
    stroke_lengths = df.groupby('stroke_id')['x_pos'].count()
    fig = plt.figure(figsize=(6, 5))
    plt.boxplot(stroke_lengths)
    plt.title(f'Stroke Lengths - {svc_file}')
    plt.ylabel('Stroke Length')
    _ensure_dir(save_path)
    if save_path:
        outfile = Path(save_path) / f"{Path(svc_file).stem}_boxplot.png"
        plt.savefig(outfile, bbox_inches="tight")
    if show:
    plt.show()
    else:
        plt.close(fig)


def print_summary_statistics(df):
    """
    Print simple descriptive statistics for trajectory and derived signals.
    """
    def stat_report(col):
        return {
            'mean': df[col].mean(),
            'median': df[col].median(),
            'std': df[col].std()
        }

    print("X Position:", stat_report('x_pos'))
    print("Y Position:", stat_report('y_pos'))
    print("Velocity:", stat_report('velocity'))
    print("Acceleration:", stat_report('acceleration'))

    num_strokes = df['stroke_id'].nunique()
    num_pen_down_events = df['pen_down'].sum() if 'pen_down' in df else 0
    duration = df['time'].max() - df['time'].min()

    print(f"Number of Strokes: {num_strokes}")
    print(f"Pen-Down Events: {num_pen_down_events}")
    print(f"Duration: {duration:.2f} seconds")


def analyze_svc_file(df, svc_file, save_path=None, show=False):
    """
    Convenience wrapper to create all per-file visuals and print stats.
    """
    plot_pen_trajectory(df, svc_file, save_path=save_path, show=show)
    plot_velocity_acceleration_histograms(df, svc_file, save_path=save_path, show=show)
    plot_stroke_length_boxplot(df, svc_file, save_path=save_path, show=show)
    print_summary_statistics(df)


def plot_dass_score_histograms(user_scores, save_path=None, show=False):
    """
    Plot histograms for depression/anxiety/stress score distributions across users.
    """
    depression_all = [score for user in user_scores for score in user_scores[user]['depression_scores']]
    anxiety_all = [score for user in user_scores for score in user_scores[user]['anxiety_scores']]
    stress_all = [score for user in user_scores for score in user_scores[user]['stress_scores']]

    fig, axs = plt.subplots(1, 3, figsize=(20, 5))
    
    axs[0].hist(depression_all, bins=20, color='lightblue', edgecolor='black')
    axs[0].set_title('Depression Scores')
    axs[0].set_xlabel('Score')
    axs[0].set_ylabel('Count')

    axs[1].hist(anxiety_all, bins=20, color='lightgreen', edgecolor='black')
    axs[1].set_title('Anxiety Scores')
    axs[1].set_xlabel('Score')
    axs[1].set_ylabel('Count')

    axs[2].hist(stress_all, bins=20, color='salmon', edgecolor='black')
    axs[2].set_title('Stress Scores')
    axs[2].set_xlabel('Score')
    axs[2].set_ylabel('Count')

    plt.tight_layout()
    _ensure_dir(save_path)
    if save_path:
        outfile = Path(save_path) / "dass_score_histograms.png"
        plt.savefig(outfile, bbox_inches="tight")
    if show:
    plt.show()
    else:
        plt.close(fig)

