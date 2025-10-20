import pandas as pd 
from sqlalchemy import create_engine, text
from dotenv import load_dotenv
import os 
from pathlib import Path
from scipy import stats 
from io import BytesIO
import base64
from dash import Dash, dcc, html, Input, Output
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import networkx as nx
import plotly.graph_objects as go




# Environment Setup
# -------------------
env_path = Path(__file__).resolve().parent / ".env"

print("Loading environment variables from:", env_path)
load_dotenv(dotenv_path=env_path, override=True)

db_user = os.getenv("db_user")
db_password = os.getenv("db_password")
db_host = os.getenv("db_host")
db_port = os.getenv("db_port")
db_name = os.getenv("db_name")


if not all([db_user, db_password, db_host, db_port, db_name]):
        raise ValueError("Variables de entorno incompletas.")

engine = create_engine(f"postgresql+psycopg2://{db_user}:{db_password}@{db_host}:{db_port}/{db_name}")

## Loading and adjusting data
# Read the entire table into a DataFrame
df = pd.read_sql_query(text("SELECT * FROM mergeddatabasesall;"), con=engine)

competitions = df.set_index("match_competitionDisplayName")["match_competitionId"].to_dict()
print(competitions)

teams = df.set_index("team_name")["team_id"].to_dict()
print(teams)

st.title("Water Polo Shot Map")

opciones = {"Shots": "shots", "Success %": "success_pct"}

eleccion = st.radio("Seleciona metrica a mostrar:", list(opciones.keys()))

metric = opciones[eleccion]


equipo = st.selectbox(
    "Selecciona un equipo:",
    list(teams.keys())
)

team = teams[equipo]

competition = st.selectbox(
    "Selecciona una competición:",
    list(competitions.keys())
)

competition_id = competitions[competition]  


def get_shot_map(metric, team, competition_id):
    fig = go.Figure()

    x_bins = [0,0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1]
    x_labels = ['far left', 'mid left', 'left', 'centre left', 'centre right', 'right', 'mid right', 'far right']

    y_bins = [0, 0.08, 0.20, 0.32, 0.48, 1]
    y_labels = ['-2m','2m-5m' , '5m-8m', '8m-12m', '12m+']

    df_filter = df[(df['team_id'] == team) & (df['match_competitionId'] == competition_id)]

    df_filter['x_bin'] = pd.cut(df_filter['shot_locationX'], bins=x_bins, labels = x_labels, right=False)
    df_filter['y_bin'] = pd.cut(df_filter['shot_locationY'], bins=y_bins, labels = y_labels, right=False)

    df_filter['overall_location'] = df_filter['x_bin'].astype(str) + ' ' + df_filter['y_bin'].astype(str)

    bin_counts = df_filter.groupby(['x_bin', 'y_bin']).size().reset_index(name='shots')


    df_shots = df_filter[df_filter['shot_isGoal'] == True]
    goal_counts = df_shots.groupby(['x_bin', 'y_bin']).size().reset_index(name='goals')
        # Merge shots and goals
    bin_counts = bin_counts.merge(goal_counts, on=['x_bin','y_bin'], how='left')

        # Add success %
    bin_counts['success_pct'] = (100 * bin_counts['goals'] / bin_counts['shots']).fillna(0).round(0)

    # Add field border
    fig.add_shape(type="rect", x0=0, x1=1, y0=0, y1=1, line=dict(color="black"))

    # Add grid lines (from bins)
    for xb in x_bins:
        fig.add_shape(type="line", x0=xb, x1=xb, y0=0, y1=1, line=dict(color="grey", width=0.5))
    for yb in y_bins:
        fig.add_shape(type="line", x0=0, x1=1, y0=yb, y1=yb, line=dict(color="grey", width=0.5))


    # Style layout
    fig.update_layout(
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[0,1]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[0,1], scaleanchor="x"),
        plot_bgcolor='lightblue',
        paper_bgcolor='lightblue',
        width=1000,
        height=600,
        margin=dict(l=0, r=0, t=40, b=40)
    )

    fig.update_layout(
    title=dict(
        text="Shot Map – Shots per Zone",
        x=0.5, xanchor="center",
        font=dict(size=20, color="black")
    )
    )


    # Add filled rectangles with opacity
    for _, row in bin_counts.iterrows():
        x_idx = list(x_labels).index(row['x_bin'])
        y_idx = list(y_labels).index(row['y_bin'])

        x_left, x_right = x_bins[x_idx], x_bins[x_idx+1]
        y_bottom, y_top = y_bins[y_idx], y_bins[y_idx+1]

        intensity = row[metric] / bin_counts[metric].max()  # normalize 0–1
        color = f"rgba(0,0,139,{0.1 + 0.6*intensity})"  # redder = more shots

        fig.add_shape(
            type="rect", x0=x_left, x1=x_right, y0=y_bottom, y1=y_top,
            fillcolor=color, line=dict(color="grey", width=1),
            layer='below'
        )
        


    fig.add_shape(type="line", x0=0, x1=1, y0=2/25, y1=2/25, line=dict(color="red", dash="dash"))
    fig.add_shape(type="line", x0=0, x1=1, y0=5/25, y1=5/25, line=dict(color="yellow", dash="dash"))
    fig.add_shape(type="line", x0=0, x1=1, y0=6/25, y1=6/25, line=dict(color="green", dash="dash"))

    fig.add_shape(type="line", x0=0, x1=1, y0=25/25, y1=25/25, line=dict(color="white"))
    # Field border
    fig.add_shape(type="rect", x0=0, x1=1, y0=0, y1=1, line=dict(color="black"))

    fig.add_shape(
        type="circle",
        xref="x", yref="y",
        x0=0.5 - 0.05, y0=0.5 - 0.05,
        x1=0.5 + 0.05, y1=0.5 + 0.05,
        line_color="white",
        line_width=3,
    )

    fig.add_annotation(x=1.02, y=2/25, text="2m", showarrow=False, font=dict(size=12, color="red"))
    fig.add_annotation(x=1.02, y=5/25, text="5m", showarrow=False, font=dict(size=12, color="yellow"))
    fig.add_annotation(x=1.02, y=6/25, text="6m", showarrow=False, font=dict(size=12, color="green"))


    # Add goals (top and bottom)
    for y_start, y_end in [(0, 0.04)]:
        fig.add_shape(type="line", x0=0.4, x1=0.4, y0=y_start, y1=y_end, line=dict(color="white", width=3), layer='below')
        fig.add_shape(type="line", x0=0.6, x1=0.6, y0=y_start, y1=y_end, line=dict(color="white", width=3), layer='below')
        fig.add_shape(type="line", x0=0.4, x1=0.6, y0=y_end, y1=y_end, line=dict(color="white", width=3), layer='below')

    
    # Add text labels at the center of each bin
    for _, row in bin_counts.iterrows():
        # Get numeric bin edges
        x_left = x_bins[row['x_bin'].cat.codes[0]] if hasattr(row['x_bin'], "cat") else None
        y_bottom = y_bins[row['y_bin'].cat.codes[0]] if hasattr(row['y_bin'], "cat") else None

        # More robust: find edges by label index
        x_idx = list(x_labels).index(row['x_bin'])
        y_idx = list(y_labels).index(row['y_bin'])

        x_left, x_right = x_bins[x_idx], x_bins[x_idx+1]
        y_bottom, y_top = y_bins[y_idx], y_bins[y_idx+1]

        x_center = (x_left + x_right) / 2
        y_center = (y_bottom + y_top) / 2

        if metric == 'success_pct':
            fig.add_trace(go.Scatter(
                x=[x_center],
                y=[y_center],
                text=[str(row[metric]) + '%'],
                mode="text",
                textfont=dict(size=10, color="black")
            ))

        elif metric == 'shots':
            fig.add_trace(go.Scatter(
                x=[x_center],
                y=[y_center],
                text=[str(row[metric])],
                mode="text",
                textfont=dict(size=10, color="black")
            ))

    fig.update_layout(showlegend=False)

    return fig

fig = get_shot_map(metric, team, competition_id)
st.plotly_chart(fig, use_container_width=True)



    
   

