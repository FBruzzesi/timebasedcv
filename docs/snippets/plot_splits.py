import plotly.graph_objects as go


def plot_splits(splits, title):
    """Plot the samples of each split. Each split is one row."""
    fig = go.Figure()

    for number, (time_train, time_forecast, y_train, y_forecast) in enumerate(splits, start=1):
        for name, times, values, color, symbol in (
            ("Train", time_train, y_train, "rgb(57, 105, 172)", "circle"),
            ("Forecast", time_forecast, y_forecast, "indianred", "diamond"),
        ):
            fig.add_scatter(
                x=times,
                y=number + values / 20,
                name=name,
                mode="markers",
                marker={"color": color, "symbol": symbol},
                legendgroup=name,
                showlegend=number == 1,
            )

    fig.update_yaxes(autorange="reversed", dtick=1, title="Split")
    fig.update_xaxes(range=["2022-12-31", "2023-02-01"])
    fig.update_layout(title=title, height=400, margin={"l": 50, "r": 20, "t": 50, "b": 30})
    return fig
