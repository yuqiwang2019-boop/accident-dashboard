import streamlit as st
import pandas as pd
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.graph_objects as go

st.set_page_config(page_title="Cycling Safety Dashboard", layout="wide")

st.title("UK Cycling Casualty Risk Dashboard🚴")

st.markdown("""
This dashboard explores long-term cycling casualty patterns in Great Britain from 1979 to 2018, 
focusing on severe injury risk across time, environment, and demographic groups.
""")

@st.cache_data
def load_data():
    df_acc = pd.read_csv("Accidents.csv")
    df_cas = pd.read_csv("Bikers.csv")

    df_acc["Date"] = pd.to_datetime(df_acc["Date"])
    df_acc["Year"] = df_acc["Date"].dt.year

    df_acc["Time"] = pd.to_datetime(df_acc["Time"], format="%H:%M", errors="coerce")
    df_acc["Hour"] = df_acc["Time"].dt.hour

    df_acc["Weekend"] = df_acc["Day"].isin(["Saturday", "Sunday"])
    df_acc["Rush_Hour"] = df_acc["Hour"].isin([7, 8, 9, 16, 17, 18])

    def time_period(hour):
        if 5 <= hour < 12:
            return "Morning"
        elif 12 <= hour < 17:
            return "Afternoon"
        elif 17 <= hour < 21:
            return "Evening"
        else:
            return "Night"

    df_acc["Time_Period"] = df_acc["Hour"].apply(time_period)

    df = df_cas.merge(df_acc, on="Accident_Index", how="left")
    df = df[df["Date"].notna()]

    df["Severe_Injury"] = df["Severity"].isin(["Serious", "Fatal"])
    df = df[df["Speed_limit"].isin([20, 30, 40, 50, 60, 70])]

    return df

df = load_data()

st.sidebar.header("Filters")

year_range = st.sidebar.slider(
    "Year Range",
    int(df["Year"].min()),
    int(df["Year"].max()),
    (int(df["Year"].min()), int(df["Year"].max()))
)

time_order = ["Morning", "Afternoon", "Evening", "Night"]

selected_time_period = st.sidebar.multiselect(
    "Time Period",
    time_order,
    default=time_order
)

day_order = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
]

selected_day = st.sidebar.multiselect(
    "Day of Week",
    day_order,
    default=day_order
)

filtered_df = df[
    df["Year"].between(year_range[0], year_range[1])
    & df["Time_Period"].isin(selected_time_period)
    & df["Day"].isin(selected_day)
]

st.header("1. Overview")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Casualties",
    f"{len(filtered_df):,}"
)

col2.metric(
    "Severe (Serious + Fatal) Injury Rate",
    f"{filtered_df['Severe_Injury'].mean():.1%}"
)

col3.metric(
    "Fatal Casualties",
    f"{(filtered_df['Severity'] == 'Fatal').sum():,}"
)


yearly_total = (
    filtered_df.groupby("Year")
    .size()
    .reset_index(name="Total Casualties")
)

yearly_severe = (
    filtered_df.groupby("Year")["Severe_Injury"]
    .sum()
    .reset_index(name="Severe Casualties")
)

yearly_combined = yearly_total.merge(
    yearly_severe,
    on="Year"
)

yearly_long = yearly_combined.melt(
    id_vars="Year",
    value_vars=["Total Casualties", "Severe Casualties"],
    var_name="Type",
    value_name="Count"
)

fig = px.line(
    yearly_long,
    x="Year",
    y="Count",
    color="Type",
    title="Cycling Casualties Over Time: Total vs Serious/Fatal",
    markers=True
)

st.plotly_chart(fig, use_container_width=True)

st.markdown("""
**Key Insight:**  
Cycling casualties generally declined over the past four decades.  
However, serious and fatal casualties began to rise again during the 2010s, highlighting an ongoing public safety concern.
""")

st.markdown("""
Still, large multi-vehicle fatal cycling accidents became substantially less common in recent decades (taking up only 27% of total 304 events after 2000).
""")

st.header("2. Temporal Risk Patterns")

col1, col2 = st.columns(2)

# Hourly accident volume
hourly_volume = (
    filtered_df.groupby("Hour")
    .size()
    .reset_index(name="Casualties")
)

fig_hour_volume = px.line(
    hourly_volume,
    x="Hour",
    y="Casualties",
    title="Cycling Casualties by Hour",
    markers=True
)

col1.plotly_chart(fig_hour_volume, use_container_width=True)

# Severe injury rate by hour
hourly_severity = (
    filtered_df.groupby("Hour")["Severe_Injury"]
    .mean()
    .mul(100)
    .reset_index(name="Severe Injury Rate (%)")
)

fig_hour_severity = px.line(
    hourly_severity,
    x="Hour",
    y="Severe Injury Rate (%)",
    title="Severe Injury Rate (%) by Hour",
    markers=True
)

col2.plotly_chart(fig_hour_severity, use_container_width=True)

st.markdown("""
**Key Insight:**  
Most cycling casualties occur during daytime commuting hours.  
However, severe injury rates are substantially higher during late-night and early-morning periods.
""")

# Severe injury rate by time period and weekend status
period_order = ["Morning", "Afternoon", "Evening", "Night"]

filtered_df = filtered_df.copy()
filtered_df["Weekend_Label"] = filtered_df["Weekend"].map({
    False: "Weekday",
    True: "Weekend"
})

weekend_period = (
    filtered_df.groupby(["Time_Period", "Weekend_Label"])["Severe_Injury"]
    .mean()
    .mul(100)
    .reset_index(name="Severe Injury Rate (%)")
)

weekend_period["Time_Period"] = pd.Categorical(
    weekend_period["Time_Period"],
    categories=period_order,
    ordered=True
)

weekend_period_pivot = weekend_period.pivot(
    index="Time_Period",
    columns="Weekend_Label",
    values="Severe Injury Rate (%)"
).reindex(period_order)

weekend_period_pivot = weekend_period_pivot.reindex(
    columns=["Weekday", "Weekend"]
)
# Make column order clear
weekend_period_pivot = weekend_period_pivot[["Weekday", "Weekend"]]

fig_weekend_period = px.imshow(
    weekend_period_pivot,
    text_auto=".1f",
    aspect="auto",
    color_continuous_scale="Blues",
    title="Severe Injury Rate (%) by Time Period and Weekend Status"
)

fig_weekend_period.update_layout(
    xaxis_title="Day Type",
    yaxis_title="Time Period",
    coloraxis_colorbar_title="Severe Injury Rate (%)"
)

st.plotly_chart(fig_weekend_period, use_container_width=True)

st.caption(
    "Percentages show the share of casualties within each group "
    "that were classified as serious or fatal."
)

st.markdown("""
Weekend severe injury rates are consistently higher than weekday rates across all time periods.  
Nighttime weekend cycling shows the highest severe injury rate, exceeding 24% of casualties.
""")

st.header("3. Environmental Risk Factors")
col1, col2 = st.columns(2)

speed_severity = (
    filtered_df.groupby("Speed_limit")["Severe_Injury"]
    .mean()
    .reset_index(name="Severe Injury Rate")
)

fig_speed = px.bar(
    speed_severity,
    x="Speed_limit",
    y="Severe Injury Rate",
    title="Severe Injury Rate by Speed Limit"
)

col1.plotly_chart(fig_speed, use_container_width=True)


light_severity = (
    filtered_df.groupby("Light_conditions")["Severe_Injury"]
    .mean()
    .reset_index(name="Severe Injury Rate")
)

fig_light = px.bar(
    light_severity,
    x="Light_conditions",
    y="Severe Injury Rate",
    title="Severe Injury Rate by Lighting Conditions"
)

col2.plotly_chart(fig_light, use_container_width=True)


st.caption(
    "Percentages show the share of casualties within each group "
    "that were classified as serious or fatal."
)

st.markdown("""
**Key Insight:**  
Severe injury rates increase steadily as road speed limits rise and as lightening conditions worsen.  
""")

speed_light = (
    filtered_df.groupby(
        ["Speed_limit", "Light_conditions"]
    )["Severe_Injury"]
    .mean()
    .mul(100)
    .reset_index(name="Severe Injury Rate (%)")
)

speed_light_pivot = speed_light.pivot(
    index="Speed_limit",
    columns="Light_conditions",
    values="Severe Injury Rate (%)"
)

fig_speed_light = px.imshow(
    speed_light_pivot,
    text_auto=".1f",
    aspect="auto",
    color_continuous_scale="Blues",
    title="Severe Injury Rate (%) by Speed Limit and Lighting"
)

fig_speed_light.update_layout(
    xaxis_title="Lighting Condition",
    yaxis_title="Speed Limit",
    coloraxis_colorbar_title="Severe Injury Rate (%)"
)

st.plotly_chart(fig_speed_light, use_container_width=True)

st.caption(
    "Higher percentages indicate a greater share of serious or fatal injuries "
    "within each road environment."
)

st.markdown("""
The combination of high speed limits and poor lighting conditions produces the highest severe injury rates.
""")

st.header("4. Demographic Risk Patterns")


age_order = [
    '6 to 10',
    '11 to 15',
    '16 to 20',
    '21 to 25',
    '26 to 35',
    '36 to 45',
    '46 to 55',
    '56 to 65',
    '66 to 75'
]

# Total casualties
age_total = (
    filtered_df.groupby("Age_Grp")
    .size()
    .reset_index(name="Total Casualties")
)

# Severe injury rate
age_severity = (
    filtered_df.groupby("Age_Grp")["Severe_Injury"]
    .mean()
    .mul(100)
    .reset_index(name="Severe Injury Rate (%)")
)

# Merge
age_combined = age_total.merge(
    age_severity,
    on="Age_Grp"
)

age_combined["Age_Grp"] = pd.Categorical(
    age_combined["Age_Grp"],
    categories=age_order,
    ordered=True
)

age_combined = age_combined.sort_values("Age_Grp")


fig_age = make_subplots(specs=[[{"secondary_y": True}]])

# Bar
fig_age.add_trace(
    go.Bar(
        x=age_combined["Age_Grp"],
        y=age_combined["Total Casualties"],
        name="Total Casualties"
    ),
    secondary_y=False
)

# Line
fig_age.add_trace(
    go.Scatter(
        x=age_combined["Age_Grp"],
        y=age_combined["Severe Injury Rate (%)"],
        name="Severe Injury Rate (%)",
        mode="lines+markers"
    ),
    secondary_y=True
)

fig_age.update_layout(
    title="Cycling Casualties and Severe Injury Risk by Age Group",
    xaxis_title="Age Group"
)

fig_age.update_yaxes(
    title_text="Total Casualties",
    secondary_y=False
)

fig_age.update_yaxes(
    title_text="Severe Injury Rate (%)",
    secondary_y=True
)

st.plotly_chart(fig_age, use_container_width=True)

st.markdown("""
**Key Insight:**  
Teenagers account for the largest share of cycling casualties, while older cyclists face substantially higher severe injury risk.
""")
