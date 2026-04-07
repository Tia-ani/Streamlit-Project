import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


st.set_page_config(
    page_title="Linear Regression Learning Lab",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'IBM Plex Sans', sans-serif;
    }

    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }

    .hero {
        border-radius: 24px;
        padding: 1.35rem 1.5rem;
        background: linear-gradient(135deg, #0f172a 0%, #1d4ed8 45%, #06b6d4 100%);
        color: white;
        box-shadow: 0 18px 50px rgba(2, 6, 23, 0.24);
        margin-bottom: 1rem;
    }

    .hero h1 {
        margin: 0;
        font-size: 2.2rem;
        line-height: 1.1;
    }

    .hero p {
        margin-top: 0.55rem;
        margin-bottom: 0;
        opacity: 0.92;
        font-size: 1rem;
    }

    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-top: 0.9rem;
    }

    .pill {
        border: 1px solid rgba(255, 255, 255, 0.25);
        border-radius: 999px;
        padding: 0.32rem 0.7rem;
        background: rgba(255, 255, 255, 0.12);
        color: white;
        font-size: 0.84rem;
    }

    .section-card {
        border-radius: 18px;
        padding: 1rem 1rem 0.5rem 1rem;
        border: 1px solid rgba(148, 163, 184, 0.25);
        background: rgba(255, 255, 255, 0.72);
        box-shadow: 0 10px 24px rgba(15, 23, 42, 0.05);
        margin-bottom: 0.8rem;
    }

    .small-note {
        color: #475569;
        font-size: 0.92rem;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


st.markdown(
    """
    <div class="hero">
        <h1>Linear Regression Learning Lab</h1>
        <p>Move the line, inspect the residuals, explore the loss surface, and watch gradient descent converge.</p>
        <div class="pill-row">
            <span class="pill">Data fitting</span>
            <span class="pill">MSE loss</span>
            <span class="pill">Contour surface</span>
            <span class="pill">Gradient descent</span>
            <span class="pill">Noise and outliers</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


def initialize_state() -> None:
    defaults = {
        "start_m": 0.0,
        "start_b": 0.0,
        "gd_path": None,
        "gd_meta": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


initialize_state()


@st.cache_data(show_spinner=False)
def generate_dataset(
    n_points: int,
    true_m: float,
    true_b: float,
    noise: float,
    outlier_fraction: float,
    outlier_strength: float,
    seed: int,
):
    rng = np.random.default_rng(seed)
    x = np.linspace(-5.0, 5.0, n_points)
    baseline = true_m * x + true_b
    y = baseline + rng.normal(0.0, noise, size=n_points)

    outlier_indices = np.array([], dtype=int)
    if outlier_fraction > 0:
        outlier_count = int(round(n_points * outlier_fraction))
        outlier_count = max(1, min(n_points, outlier_count))
        outlier_indices = rng.choice(n_points, size=outlier_count, replace=False)
        y[outlier_indices] += rng.normal(0.0, outlier_strength, size=outlier_count)

    return x, y, outlier_indices


def mse(x: np.ndarray, y: np.ndarray, m: float, b: float) -> float:
    residuals = y - (m * x + b)
    return float(np.mean(residuals**2))


def rmse(x: np.ndarray, y: np.ndarray, m: float, b: float) -> float:
    return float(math.sqrt(mse(x, y, m, b)))


def gradients(x: np.ndarray, y: np.ndarray, m: float, b: float):
    predictions = m * x + b
    errors = predictions - y
    dm = float((2.0 / len(x)) * np.sum(errors * x))
    db = float((2.0 / len(x)) * np.sum(errors))
    return dm, db


def r2_score(y: np.ndarray, y_hat: np.ndarray) -> float:
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    if ss_tot == 0:
        return 1.0
    return 1.0 - ss_res / ss_tot


def closed_form_solution(x: np.ndarray, y: np.ndarray):
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    denominator = float(np.sum((x - x_mean) ** 2))
    if denominator == 0:
        return 0.0, y_mean
    m_star = float(np.sum((x - x_mean) * (y - y_mean)) / denominator)
    b_star = float(y_mean - m_star * x_mean)
    return m_star, b_star


def gradient_descent_path(
    x: np.ndarray,
    y: np.ndarray,
    start_m: float,
    start_b: float,
    learning_rate: float,
    steps: int,
):
    records = []
    m = float(start_m)
    b = float(start_b)

    for step in range(steps + 1):
        current_loss = mse(x, y, m, b)
        records.append(
            {
                "step": step,
                "m": m,
                "b": b,
                "loss": current_loss,
            }
        )
        if not np.isfinite(current_loss):
            break
        if step == steps:
            break
        dm, db = gradients(x, y, m, b)
        m = m - learning_rate * dm
        b = b - learning_rate * db
        if not np.isfinite(m) or not np.isfinite(b):
            break

    return pd.DataFrame(records)


@st.cache_data(show_spinner=False)
def loss_surface(x: np.ndarray, y: np.ndarray, m_values: np.ndarray, b_values: np.ndarray):
    grid = np.zeros((len(b_values), len(m_values)))
    for i, b in enumerate(b_values):
        for j, m in enumerate(m_values):
            grid[i, j] = mse(x, y, float(m), float(b))
    return grid


@st.cache_data(show_spinner=False)
def simulate_learning_rates(
    x: np.ndarray,
    y: np.ndarray,
    start_m: float,
    start_b: float,
    alphas: tuple,
    steps: int,
):
    simulations = {}
    for alpha in alphas:
        simulations[alpha] = gradient_descent_path(x, y, start_m, start_b, alpha, steps)
    return simulations


with st.sidebar:
    st.header("Controls")
    dataset_type = st.selectbox(
        "Dataset preset",
        ["Clean", "Noisy", "Outliers", "Custom"],
        index=1,
    )

    st.subheader("Synthetic data")
    true_m = st.slider("True slope", -5.0, 5.0, 1.8, 0.1)
    true_b = st.slider("True intercept", -10.0, 10.0, -1.0, 0.1)
    n_points = st.slider("Number of points", 15, 200, 60, 1)
    seed = st.number_input("Random seed", min_value=0, max_value=9999, value=7, step=1)

    noise_level = st.slider("Noise level", 0.0, 5.0, 0.9, 0.1)
    outlier_fraction = st.slider("Outlier fraction", 0.0, 0.35, 0.08, 0.01)
    outlier_strength = st.slider("Outlier strength", 0.0, 20.0, 8.0, 0.5)

    if dataset_type == "Clean":
        effective_noise = 0.0
        effective_outliers = 0.0
    elif dataset_type == "Noisy":
        effective_noise = noise_level
        effective_outliers = 0.0
    elif dataset_type == "Outliers":
        effective_noise = min(noise_level, 1.2)
        effective_outliers = max(outlier_fraction, 0.1)
    else:
        effective_noise = noise_level
        effective_outliers = outlier_fraction

    st.subheader("Model start")
    start_m = st.slider("Current slope (m)", -10.0, 10.0, float(st.session_state.start_m), 0.01)
    start_b = st.slider("Current intercept (b)", -15.0, 15.0, float(st.session_state.start_b), 0.01)
    learning_rate = st.slider("Learning rate", 0.001, 0.5, 0.05, 0.001)
    gd_steps = st.slider("Gradient descent steps", 5, 200, 35, 1)

    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("Reset start"):
            st.session_state.start_m = 0.0
            st.session_state.start_b = 0.0
            st.session_state.gd_path = None
            st.session_state.gd_meta = None
            st.rerun()
    with col_b:
        if st.button("Use data fit"):
            st.session_state.start_m = true_m
            st.session_state.start_b = true_b
            st.session_state.gd_path = None
            st.session_state.gd_meta = None
            st.rerun()

    st.session_state.start_m = start_m
    st.session_state.start_b = start_b


x, y, outlier_indices = generate_dataset(
    n_points=n_points,
    true_m=true_m,
    true_b=true_b,
    noise=effective_noise,
    outlier_fraction=effective_outliers,
    outlier_strength=outlier_strength,
    seed=int(seed),
)

optimal_m, optimal_b = closed_form_solution(x, y)
current_loss = mse(x, y, start_m, start_b)
current_rmse = rmse(x, y, start_m, start_b)
current_r2 = r2_score(y, start_m * x + start_b)
optimal_loss = mse(x, y, optimal_m, optimal_b)

summary_left, summary_mid, summary_right, summary_extra = st.columns(4)
summary_left.metric("Current MSE", f"{current_loss:.4f}")
summary_mid.metric("Current RMSE", f"{current_rmse:.4f}")
summary_right.metric("R2", f"{current_r2:.4f}")
summary_extra.metric("Best-fit MSE", f"{optimal_loss:.4f}")

if st.button("Run gradient descent"):
    path = gradient_descent_path(x, y, start_m, start_b, learning_rate, gd_steps)
    st.session_state.gd_path = path
    st.session_state.gd_meta = {
        "learning_rate": learning_rate,
        "steps": gd_steps,
    }
    st.toast("Gradient descent path updated")

if st.session_state.gd_path is None:
    st.session_state.gd_path = gradient_descent_path(x, y, start_m, start_b, learning_rate, gd_steps)
    st.session_state.gd_meta = {
        "learning_rate": learning_rate,
        "steps": gd_steps,
    }

path_df = st.session_state.gd_path
path_df = path_df.copy()
path_df["loss_change"] = path_df["loss"].diff().fillna(0.0)

info_col1, info_col2 = st.columns([2, 1])
with info_col1:
    st.markdown(
        """
        <div class="section-card">
        <b>How to read this app</b><br>
        The data points are generated from a hidden linear rule, while the sliders control the model's guessed line.
        As you move the line, you will see residuals, MSE, and the optimization path update in real time.
        </div>
        """,
        unsafe_allow_html=True,
    )
with info_col2:
    st.markdown(
        f"""
        <div class="section-card">
        <b>Current learning rate</b><br>
        <span class="small-note">{learning_rate:.3f}</span><br>
        <b>Data preset</b><br>
        <span class="small-note">{dataset_type}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_fit_figure(show_residuals: bool = True):
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="markers",
            name="Data",
            marker=dict(size=9, color="#0f172a", opacity=0.85, line=dict(width=0.6, color="#ffffff")),
            hovertemplate="x=%{x:.2f}<br>y=%{y:.2f}<extra></extra>",
        )
    )

    line_x = np.array([float(np.min(x)) - 0.5, float(np.max(x)) + 0.5])
    fig.add_trace(
        go.Scatter(
            x=line_x,
            y=start_m * line_x + start_b,
            mode="lines",
            name="Current line",
            line=dict(color="#f97316", width=4),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=line_x,
            y=optimal_m * line_x + optimal_b,
            mode="lines",
            name="Least-squares line",
            line=dict(color="#16a34a", width=3, dash="dash"),
        )
    )

    if show_residuals:
        residual_x = []
        residual_y = []
        for xi, yi in zip(x, y):
            residual_x.extend([xi, xi, None])
            residual_y.extend([yi, start_m * xi + start_b, None])
        fig.add_trace(
            go.Scatter(
                x=residual_x,
                y=residual_y,
                mode="lines",
                name="Residuals",
                line=dict(color="rgba(248, 113, 113, 0.5)", width=1.5),
                hoverinfo="skip",
            )
        )

    fig.update_layout(
        margin=dict(l=10, r=10, t=35, b=10),
        height=520,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis_title="x",
        yaxis_title="y",
    )
    return fig


tab_data, tab_error, tab_landscape, tab_gd, tab_lr, tab_noise = st.tabs(
    [
        "Data & line fit",
        "Error / MSE",
        "Loss landscape",
        "Gradient descent",
        "Learning rate experiments",
        "Noise & outliers",
    ]
)

with tab_data:
    st.markdown(
        '<div class="section-card"><b>Data & line fit</b><br>Drag the line parameters and watch how the line shifts against the generated points. The best-fit line is shown as a dashed guide for comparison.</div>',
        unsafe_allow_html=True,
    )
    st.plotly_chart(build_fit_figure(show_residuals=False), use_container_width=True)
    st.caption(f"Best-fit line: m = {optimal_m:.3f}, b = {optimal_b:.3f}")

with tab_error:
    st.markdown(
        '<div class="section-card"><b>Error / loss</b><br>Residual lines show the vertical distance from each point to the current line. MSE squares those distances, so large misses matter more than small ones.</div>',
        unsafe_allow_html=True,
    )
    error_fig = build_fit_figure(show_residuals=True)
    st.plotly_chart(error_fig, use_container_width=True)
    residuals = y - (start_m * x + start_b)
    residual_table = pd.DataFrame(
        {
            "x": x,
            "actual y": y,
            "predicted y": start_m * x + start_b,
            "residual": residuals,
            "squared error": residuals**2,
        }
    )
    st.dataframe(residual_table.head(12), use_container_width=True, hide_index=True)

with tab_landscape:
    st.markdown(
        '<div class="section-card"><b>Loss landscape</b><br>This contour plot shows how MSE changes over parameter space. The gradient descent path moves downhill toward the lowest loss region.</div>',
        unsafe_allow_html=True,
    )
    m_span = max(4.0, abs(start_m) + 3.0)
    b_span = max(6.0, float(np.std(y)) * 3.0)
    m_values = np.linspace(start_m - m_span, start_m + m_span, 70)
    b_values = np.linspace(start_b - b_span, start_b + b_span, 70)
    surface = loss_surface(x, y, m_values, b_values)

    contour_fig = go.Figure()
    contour_fig.add_trace(
        go.Contour(
            x=m_values,
            y=b_values,
            z=surface,
            colorscale="Viridis",
            contours=dict(showlabels=True),
            colorbar=dict(title="MSE"),
        )
    )
    contour_fig.add_trace(
        go.Scatter(
            x=[optimal_m],
            y=[optimal_b],
            mode="markers",
            name="Closed-form optimum",
            marker=dict(size=14, color="#16a34a", symbol="x"),
        )
    )
    contour_fig.add_trace(
        go.Scatter(
            x=path_df["m"],
            y=path_df["b"],
            mode="lines+markers",
            name="GD path",
            line=dict(color="#f97316", width=3),
            marker=dict(size=6),
        )
    )
    contour_fig.add_trace(
        go.Scatter(
            x=[start_m],
            y=[start_b],
            mode="markers",
            name="Current model",
            marker=dict(size=12, color="#0f172a"),
        )
    )
    contour_fig.update_layout(
        template="plotly_white",
        height=560,
        xaxis_title="Slope (m)",
        yaxis_title="Intercept (b)",
        margin=dict(l=10, r=10, t=35, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    st.plotly_chart(contour_fig, use_container_width=True)

with tab_gd:
    st.markdown(
        '<div class="section-card"><b>Gradient descent</b><br>Each step uses the slope of the loss function to move the parameters downhill. Smaller steps are stable but slow; larger steps may overshoot or diverge.</div>',
        unsafe_allow_html=True,
    )
    if len(path_df) > 1:
        selected_step = st.slider("Inspect optimization step", 0, int(path_df["step"].max()), int(path_df["step"].min()), 1)
        chosen = path_df.loc[path_df["step"] == selected_step].iloc[0]
    else:
        selected_step = 0
        chosen = path_df.iloc[0]

    step_col1, step_col2, step_col3 = st.columns(3)
    step_col1.metric("Selected m", f"{chosen['m']:.4f}")
    step_col2.metric("Selected b", f"{chosen['b']:.4f}")
    step_col3.metric("Selected loss", f"{chosen['loss']:.4f}")

    gd_fig = make_subplots(rows=1, cols=2, subplot_titles=("Parameter path", "Loss over steps"))
    gd_fig.add_trace(
        go.Scatter(
            x=path_df["m"],
            y=path_df["b"],
            mode="lines+markers",
            line=dict(color="#2563eb", width=3),
            marker=dict(size=7),
            name="Path",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    gd_fig.add_trace(
        go.Scatter(
            x=[chosen["m"]],
            y=[chosen["b"]],
            mode="markers",
            marker=dict(size=14, color="#f97316"),
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    gd_fig.add_trace(
        go.Scatter(
            x=path_df["step"],
            y=path_df["loss"],
            mode="lines+markers",
            line=dict(color="#7c3aed", width=3),
            marker=dict(size=6),
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    gd_fig.update_xaxes(title_text="m", row=1, col=1)
    gd_fig.update_yaxes(title_text="b", row=1, col=1)
    gd_fig.update_xaxes(title_text="Iteration", row=1, col=2)
    gd_fig.update_yaxes(title_text="MSE", row=1, col=2)
    gd_fig.update_layout(height=500, template="plotly_white", margin=dict(l=10, r=10, t=45, b=10))
    st.plotly_chart(gd_fig, use_container_width=True)

    st.dataframe(path_df.head(12), use_container_width=True, hide_index=True)

with tab_lr:
    st.markdown(
        '<div class="section-card"><b>Learning rate experiments</b><br>Compare three step sizes on the same data. Good learning rates fall smoothly; too small barely moves, while too large can bounce or blow up.</div>',
        unsafe_allow_html=True,
    )
    alpha_small = max(0.001, learning_rate / 4.0)
    alpha_mid = learning_rate
    alpha_large = min(0.5, learning_rate * 4.0)
    alpha_values = tuple(dict.fromkeys([round(alpha_small, 4), round(alpha_mid, 4), round(alpha_large, 4)]))
    simulations = simulate_learning_rates(x, y, start_m, start_b, alpha_values, gd_steps)

    lr_fig = go.Figure()
    for alpha_value, df in simulations.items():
        if alpha_value == alpha_small:
            name = f"small alpha = {alpha_value:.3f}"
            color = "#0ea5e9"
        elif alpha_value == alpha_mid:
            name = f"current alpha = {alpha_value:.3f}"
            color = "#f97316"
        else:
            name = f"large alpha = {alpha_value:.3f}"
            color = "#ef4444"
        lr_fig.add_trace(
            go.Scatter(
                x=df["step"],
                y=df["loss"],
                mode="lines+markers",
                name=name,
                line=dict(color=color, width=3),
                marker=dict(size=5),
            )
        )
    lr_fig.update_layout(
        template="plotly_white",
        height=520,
        xaxis_title="Iteration",
        yaxis_title="MSE",
        margin=dict(l=10, r=10, t=35, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    st.plotly_chart(lr_fig, use_container_width=True)

    comparison_rows = []
    for alpha_value, df in simulations.items():
        comparison_rows.append(
            {
                "learning rate": alpha_value,
                "final loss": float(df["loss"].iloc[-1]),
                "final m": float(df["m"].iloc[-1]),
                "final b": float(df["b"].iloc[-1]),
                "steps completed": int(df["step"].iloc[-1]),
            }
        )
    st.dataframe(pd.DataFrame(comparison_rows), use_container_width=True, hide_index=True)

with tab_noise:
    st.markdown(
        '<div class="section-card"><b>Noise & outliers</b><br>Noise adds small random variation, while outliers can pull the line much harder because MSE squares their errors. Compare the raw points with the least-squares fit to see the shift.</div>',
        unsafe_allow_html=True,
    )
    noise_fig = make_subplots(rows=1, cols=2, subplot_titles=("Current dataset", "Residual magnitude"))
    highlight = np.zeros(len(x), dtype=int)
    if len(outlier_indices) > 0:
        highlight[outlier_indices] = 1

    noise_fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="markers",
            marker=dict(
                size=10,
                color=highlight,
                colorscale=[[0, "#0f172a"], [1, "#ef4444"]],
                showscale=False,
            ),
            name="Data",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    line_x = np.array([float(np.min(x)) - 0.5, float(np.max(x)) + 0.5])
    noise_fig.add_trace(
        go.Scatter(
            x=line_x,
            y=optimal_m * line_x + optimal_b,
            mode="lines",
            line=dict(color="#16a34a", width=4),
            name="Best fit",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    residual_magnitudes = np.abs(y - (optimal_m * x + optimal_b))
    noise_fig.add_trace(
        go.Bar(
            x=np.arange(len(x)),
            y=residual_magnitudes,
            marker_color="#1d4ed8",
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    noise_fig.update_layout(template="plotly_white", height=520, margin=dict(l=10, r=10, t=45, b=10))
    noise_fig.update_xaxes(title_text="Point index", row=1, col=2)
    noise_fig.update_yaxes(title_text="Absolute residual", row=1, col=2)
    st.plotly_chart(noise_fig, use_container_width=True)

    st.caption(
        "Red points are injected outliers. If you want a stronger demonstration of sensitivity, increase the outlier strength and rerun gradient descent."
    )

st.divider()
st.caption(
    "Recommended next step: run the app locally with streamlit run app.py, then tune the noise, outlier, and learning-rate sliders to compare stable and unstable training."
)
