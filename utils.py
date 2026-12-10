import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (accuracy_score, confusion_matrix,ConfusionMatrixDisplay)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree

#References

data_d="data"
stream_file=[f"StreamingHistory_music_{i}.json" for i in range(3)]
playlist_file="Playlist1.json"
days_file="days_week.csv"
academic_file="academic_calendar.csv"
timezone="America/Los_Angeles"

ms_min=60000
skip_ms=30000
latenight_end=5
recent_window=5

class_col="play_type"
skip_label="skip"
listen_label="listen"

time_features=["hour","is_weekend","in_session"]
lib_features=["n_playlists","track_prior_plays","artist_prior_plays"]
hist_features=["plays_so_far_today","prev_skip","skips_last_5"]
feature_col=time_features+lib_features+hist_features

rand_seed=0
test_size=0.25

#Loading

def load_stream_hist(file_list=None):
    """Stacks the StreamingHistory JSON files"""
    if file_list is None:
        file_list=stream_file
    frames=[pd.read_json(file_name) for file_name in file_list]
    return pd.concat(frames,ignore_index=True)

def load_playlist(file_name=playlist_file):
    """Takes nested playlist file and makes one row per playlist track"""
    ##
    with open(file_name,encoding="utf-8") as in_file:
        playlists=json.load(in_file)["playlists"]
    rows=[]
    for playlist in playlists:
        for item in playlist["items"]:
            track=item["track"]
            if track is None:
                continue
            rows.append({"playlist_name": playlist["name"],"trackName": track["trackName"],
                         "artistName": track["artistName"],"albumName": track["albumName"],"addedDate": item["addedDate"],})    
    playlist_df=pd.DataFrame(rows)
    playlist_df["addedDate"]=pd.to_datetime(playlist_df["addedDate"])
    return playlist_df

def load_cal(start,end,days_file=days_file,academic_file=academic_file):
    """Builds Calendar Table, one row per day with the day of week and whether school is in session
        Joins the days_week csv on day_week day is labeled by looping over academic calendar ranges"""
    days_df=pd.read_csv(days_file)
    academic_df=pd.read_csv(academic_file)
    calendar_df=pd.DataFrame({"date":pd.date_range(start,end)})
    calendar_df["day_of_week"]=calendar_df["date"].dt.dayofweek
    calendar_df=calendar_df.merge(days_df,on="day_of_week",how="left")
    calendar_df["term"]=None
    calendar_df["in_session"]=np.nan

    for row_num in range(len(academic_df)):
        term_start=academic_df.loc[row_num, "start_date"]
        term_end=academic_df.loc[row_num, "end_date"]
        in_range=(calendar_df["date"]>=term_start) & (calendar_df["date"]<=term_end)
        calendar_df.loc[in_range, "term"]=academic_df.loc[row_num, "term"]
        calendar_df.loc[in_range, "in_session"]=academic_df.loc[row_num, "in_session"]

    if calendar_df["term"].isna().any():
        raise ValueError("Some dates arent covered")
    calendar_df["in_session"]=calendar_df["in_session"].astype(int)
    return calendar_df

# Cleaning

def clean_stream_hist(stream_df):
    """drops dupes and missing values, converts time to local, adds time label columns"""
    clean_df=stream_df.drop_duplicates().dropna().copy()
    end_times=pd.to_datetime(clean_df["endTime"]).dt.tz_localize("UTC")
    clean_df["endTime"]=end_times.dt.tz_convert(timezone).dt.tz_localize(None)
    clean_df=clean_df.sort_values("endTime", kind="stable").reset_index(drop=True)

    clean_df["date"]=clean_df["endTime"].dt.normalize()
    clean_df["hour"]=clean_df["endTime"].dt.hour
    clean_df["minutes_played"]=clean_df["msPlayed"]/ms_min
    is_skip=clean_df["msPlayed"]<skip_ms
    clean_df[class_col]=np.where(is_skip, skip_label, listen_label)
    return clean_df

def add_hist_features(plays_df):
    """add features to describe what happens before a play, looking at earlier plays and excluding the current play"""
    result_df=plays_df.copy()
    is_skip=(result_df[class_col]==skip_label).astype(int)
    ##
    result_df["track_prior_plays"]=result_df.groupby(["artistName","trackName"]).cumcount()
    result_df["artist_prior_plays"]=result_df.groupby("artistName").cumcount()
    result_df["plays_so_far_today"]=result_df.groupby("date").cumcount()

    skip_by_day=is_skip.groupby(result_df["date"])
    result_df["prev_skip"]=skip_by_day.shift(1).fillna(0).astype(int)
    ##
    result_df["skips_last_5"]=skip_by_day.transform(lambda day_skips: day_skips.shift(1).rolling(recent_window,min_periods=1).sum()).fillna(0)
    return result_df

def summary_playlist_tracks(playlist_df):
    """makes playlist table one row per track"""
    summary_df=(playlist_df.groupby(["artistName","trackName"])["playlist_name"].nunique().reset_index(name="n_playlists"))
    return summary_df

# Merging
def table_merge(plays_df,track_summary_df,calendar_df):
    """joins three tables into one plays table"""
    merged_df=plays_df.merge(track_summary_df,on=["artistName","trackName"],how="left")
    merged_df["n_playlists"]=merged_df["n_playlists"].fillna(0).astype(int)
    merged_df=merged_df.merge(calendar_df,on="date",how="left")
    return merged_df

# Aggregation

def create_daily_summary(merged_df,calendar_df):
    """Aggregates plays to a singular row per day"""
    ##
    date_group=merged_df.groupby("date")
    daily_df=pd.DataFrame({"n_plays": date_group.size(),
        "minutes_listened": date_group["minutes_played"].sum(),
        "skip_rate": date_group[class_col].apply(lambda col:(col==skip_label).mean()),
        "unique_artists": date_group["artistName"].nunique(),
        "playlist_share": date_group["n_playlists"].apply(lambda col: (col>0).mean()),
        "late_night_share": date_group["hour"].apply(lambda col: (col<latenight_end).mean())})

    daily_df=daily_df.reset_index().merge(calendar_df,on="date",how="right")
    daily_df["n_plays"]=daily_df["n_plays"].fillna(0).astype(int)
    daily_df["minutes_listened"]= daily_df["minutes_listened"].fillna(0)
    daily_df["unique_artists"]=daily_df["unique_artists"].fillna(0).astype(int)
    return daily_df

def hours_per_month(daily_df):
    """returns hours listened per month"""
    ##
    month_label=daily_df["date"].dt.strftime("%Y-%m")
    return daily_df.groupby(month_label)["minutes listened"].sum/60

def top_artists(merged_df):
    """returns artists with most hours listened"""
    hours=merged_df.groupby("artistName")["minutes_played"].sum()/60
    return hours.sort_values(ascending=False).head(10)

def plays_weekday(merged_df):
    """counts plays for every day of the week by the hour"""  
    ##
    count=pd.crosstab(merged_df["day_of_week"],merged_df["hour"])
    return count.reindex(columns=range(24),fill_value=0)

# Stats

def t_test(a,b):
    """two tailed two sample t-test, equal variances not assumed"""
    t_stat,p_value=stats.ttest_ind(a.dropna(),b.dropna(),equal_var=False)
    return t_stat,p_value

# Plotting

def plt_daily_min(daily_df,window=7): #window gives weekly avg
    """line chart of daily minutes listened w/ a rolling average of current day and the 6 days prior"""
    roll_avg=daily_df["minutes_listened"].rolling(window,min_periods=1).mean()
    plt.figure(figsize=(12,4))
    plt.plot(daily_df["date"],daily_df["minutes_listened"],color="lightblue",label="Daily Minutes")
    plt.plot(daily_df["date"],roll_avg, color="darkblue",linewidth=2,label="7 day average")
    plt.title("Minutes Listened per Day")
    plt.xlabel("Date")
    plt.ylabel("Minutes")
    plt.legend()
    plt.grid(axis="y",alpha=0.3)
    plt.tight_layout() #makes things fit nicer
    plt.show()

def plt_skip_rate_by_group(df,group_col,title,x_label,group_labels=None):
    ##
    rate=df.groupby(group_col)[class_col].apply(lambda col:(col==skip_label).mean())
    label=group_labels if group_labels is not None else [str(label) for label in rate.index]
    plt.figure(figsize=(10,4))
    bars=plt.bar(label,rate.values,color="lightcoral")
    for bar,skip_rate in zip(bars,rate.values):
        plt.text(bar.get_x()+bar.get_width()/2,skip_rate+0.01,f"{skip_rate:.1%}", ha="center", va="bottom")
    plt.title(title)
    plt.xlabel(x_label)
    plt.ylabel("Share of plays defined as skips")
    plt.ylim(0,1)
    plt.grid(axis="y",alpha=0.3)
    plt.tight_layout()
    plt.show()

    

def plt_hr_heat(count_df):
    """creates a heat map of plays by days of the week in the rows and hour of the day in the columns"""
    day_names = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
    plt.figure(figsize=(12, 4))
    ##
    plt.imshow(count_df.values, aspect="auto", cmap="YlOrRd")
    plt.colorbar(label="# of plays")
    plt.yticks(range(7), day_names)
    plt.xticks(range(0, 24, 2), [f"{hour}:00" for hour in range(0, 24, 2)])
    plt.title("Plays by Day of Week")
    plt.xlabel("Hour of day")
    plt.tight_layout()
    plt.show()

def plt_top_artist(hrs_ser):
    """creates a bar chart showing top artists ranked by hours listened"""
    plt.figure(figsize=(10,5))
    plt.barh(hrs_ser.index[::-1],hrs_ser.values[::-1],color="darkgreen")
    plt.title(f"Top {len(hrs_ser)} Artists Ranked by Hours Listened")
    plt.xlabel("Hours")
    plt.grid(axis="x",alpha=0.3)
    plt.tight_layout()
    plt.show()

def plt_skip_by_hour(merged_df):
    """creates a line Chart showing skip rate for each hour of the day"""
    rate=merged_df.groupby("hour")[class_col].apply(lambda col:(col==skip_label).mean())
    plt.figure(figsize=(10,4))
    plt.plot(rate.index,rate.values,marker="o",color="red")
    plt.axhline((merged_df[class_col]==skip_label).mean(),color="gray",linestyle=":",label="Overall Skip Rate")
    plt.title("Skip Rate per Hour of the Day")
    plt.xlabel("Hour")
    plt.ylabel("Share of Plays Defined as Skips")
    plt.xticks(range(0,24,2))
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

def plt_class_dist(class_ser):
    """creates a bar chart of how many plays fall in a class"""
    count=class_ser.value_counts()
    plt.figure(figsize=(6,4))
    bars=plt.bar(count.index,count.values,color=["red","blue"])
    ##
    for bar,bar_count in zip(bars,count.values):
        percent=bar_count/count.sum()
        plt.text(bar.get_x()+bar.get_width()/2,bar_count,f"{bar_count:,}\n({percent:.1%})",
                 ha="center", va="bottom")
    plt.title("Class Distribution of play_type")
    plt.ylabel("Number of plays")
    plt.ylim(0,count.max()* 1.2)
    plt.tight_layout()
    plt.show()

# Classification

def split_data(merged_df,feature_columns=None,test_size=0.25):
    """makes a random stratified train test split"""
    if feature_columns is None:
        feature_columns=feature_col
    X=merged_df[feature_columns]
    y=merged_df[class_col]
    return train_test_split(X,y,test_size=0.25, random_state=rand_seed,stratify=y)

def score_model(model,X_test,y_test):
    """scores a fitted classifier based on the test set"""
    y_pred=model.predict(X_test)
    label=[skip_label,listen_label]
    return {"accuracy":accuracy_score(y_test,y_pred),"predictions":y_pred,"confusion matrix": confusion_matrix(y_test,y_pred,labels=label)}

def baseline_accuracy(y_train,y_test):
    """accuracy in guessing most common training class"""
    baseline_label=y_train.value_counts().idxmax()
    return (y_test==baseline_label).mean()

def plt_decision_tree(tree,feature_columns,max_depth=3):
    """creates a decision tree"""
    plt.figure(figsize=(12,6))
    plot_tree(tree,feature_names=feature_columns,class_names=list(tree.classes_),filled=True,rounded=True,max_depth=max_depth)
    plt.title(f"Decision Tree {max_depth} Levels Shown")
    plt.show()

def plt_feature_importance(tree,feature_columns):
    """creates a bar chart showing which features were most important for the decision tree"""
    important=pd.Series(tree.feature_importances_,index=feature_columns)
    important=important.sort_values()
    plt.barh(important.index,important.values,color="rebeccapurple")
    plt.title("Decision Tree Feature Importance")
    plt.xlabel("Importance")
    plt.grid(axis="x",alpha=0.3)
    plt.tight_layout()
    plt.show()

def build_kNN(k):
    """builds kNN classifier with min-maxed features"""
    return make_pipeline(MinMaxScaler(),KNeighborsClassifier(n_neighbors=k,metric="euclidean"))

def build_tree(max_depth):
    """entropy splitting decision tree classifier"""
    return DecisionTreeClassifier(criterion="entropy",max_depth=max_depth,random_state=rand_seed)

def tree_tuner(X_train,y_train,depth,folds=5):
    """cross validates accuracy on training data for each max depth option"""
    rows=[]    
    for depth in depth:
        accuracy=cross_val_score(build_tree(depth),X_train,y_train,cv=folds)
        rows.append({"max_depth":depth,"mean_cv_accuracy": np.mean(accuracy)})
    return pd.DataFrame(rows)

def kNN_tuner(X_train,y_train,k_val,folds=5):
    """cross validates accuracy on training data for each k value"""
    rows=[]
    for k in k_val:
        accuracy=cross_val_score(build_kNN(k),X_train,y_train,cv=folds)
        rows.append({"k":k,"mean_cv_accuracy":np.mean(accuracy)})
    return pd.DataFrame(rows)

def plt_confusion_matrix(model_result):
    """Comparison confusion matrices with columns being predicted values and rows being actual values"""
    label=[skip_label,listen_label]
    fig,axes=plt.subplots(1,len(model_result))
    for axis, (model_name, results) in zip(np.atleast_1d(axes),model_result.items()):
        disp=ConfusionMatrixDisplay(confusion_matrix=results["confusion matrix"],display_labels=label)
        disp.plot(ax=axis,cmap="Blues",values_format="d",colorbar=False)
        axis.set_title(f"{model_name} accuracy {results['accuracy']:.1%}")
    plt.tight_layout()
    plt.show()

def fit_kNN(X_train,y_train,k):
    kNN_clf=build_kNN(k)
    kNN_clf.fit(X_train,y_train)
    return kNN_clf

def fit_tree(X_train,y_train,max_depth):
    tree_clf=build_tree(max_depth)
    tree_clf.fit(X_train,y_train)
    return tree_clf

def best_val(tuning_df,column):
    """returns best k or max depth value"""
    best_row=tuning_df.loc[tuning_df["mean_cv_accuracy"].idxmax()]
    return int(best_row[column])