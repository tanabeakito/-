#元データから振幅比、位相差、コヒーレンスなどの各特徴量を解析する
#Bthetaはkeyenceのch1のBrarrayからとっている
#N=で任意の点数を取る。基本的にN_cohはNの半分とする
#結果はcsv形式で一番下にあるファイルパスに保存される(上書きなので注意)
import numpy as np
import pandas as pd
from scipy import signal
import os

N=1024
N_coh=512

def file_list_2023(logfile_path):
    df = pd.read_excel(logfile_path)
    df = df[
        df.iloc[:, 0].apply(lambda x: str(x).isdigit()) &
        df.iloc[:, 1].apply(lambda x: str(x).isdigit())
    ].copy()

    df["SN"] = df.iloc[:, 0].astype(int)
    df["DL850"] = df.iloc[:, 2].astype(int)
    df["keyence"] = df.iloc[:, 3].astype(int)
    df["Irmp"] = df.iloc[:, 8].astype(float)
    df["frmp"] = df.iloc[:, 9].astype(float) * 1000
    df["sudden_change"] = df.iloc[:, 19].astype(float)

    recategory = df.iloc[:, 12].astype(str)
    df["all"] = True
    df["valid"] = df.iloc[:, 12].notna()
    df["minor"] = recategory.str.contains("マイナーコラプス", na=False)
    df["early"] = recategory.str.contains("早めコラプス", na=False)

    df["valid"] = df["valid"].astype(int)
    df["minor"] = df["minor"].astype(int)
    df["early"] = df["early"].astype(int)
    df["all"] = df["all"].astype(int)

    plasma_ = df.iloc[:, 11].astype(str)
    df["plasma"] = plasma_.str.contains("n", na=True)
    df["plasma"] = df["plasma"].astype(int)

    sn_and_dl850 = df[["SN", "DL850", "keyence", "Irmp", "frmp", "all", "valid", "minor", "early", "plasma","sudden_change"]].reset_index(drop=True)
    sn_and_dl850["phase"] = np.nan
    sn_and_dl850["amp"] = np.nan
    sn_and_dl850["coherence"] = np.nan
    sn_and_dl850["q_mean"] = np.nan
    sn_and_dl850["Vloop"] = np.nan
    return sn_and_dl850

def file_list_2024(logfile_path):
    df = pd.read_excel(logfile_path)
    df = df[
        df.iloc[:, 0].apply(lambda x: str(x).isdigit()) &
        df.iloc[:, 1].apply(lambda x: str(x).isdigit())
    ].copy()

    df["SN"] = df.iloc[:, 0].astype(int)
    df["DL850"] = df.iloc[:, 1].astype(int)
    df["keyence"] = df.iloc[:, 2].astype(int)
    df["Irmp"] = df.iloc[:, 7].astype(float)
    df["frmp"] = df.iloc[:, 8].astype(float) * 1000
    df["sudden_change"] = df.iloc[:, 19].astype(float)-0.3

    recategory = df.iloc[:, 11].astype(str)
    df["all"] = True
    df["valid"] = df.iloc[:, 11].notna()
    df["minor"] = recategory.str.contains("マイナーコラプス", na=False)
    df["early"] = recategory.str.contains("早めコラプス", na=False)

    df["valid"] = df["valid"].astype(int)
    df["minor"] = df["minor"].astype(int)
    df["early"] = df["early"].astype(int)
    df["all"] = df["all"].astype(int)

    plasma_ = df.iloc[:, 10].astype(str)
    df["plasma"] = plasma_.str.contains("n", na=True)
    df["plasma"] = df["plasma"].astype(int)

    sn_and_dl850 = df[["SN", "DL850", "keyence", "Irmp", "frmp", "all", "valid", "minor", "early", "plasma","sudden_change"]].reset_index(drop=True)
    sn_and_dl850["phase"] = np.nan
    sn_and_dl850["amp"] = np.nan
    sn_and_dl850["coherence"] = np.nan
    sn_and_dl850["q_mean"] = np.nan
    sn_and_dl850["Vloop"] = np.nan
    return sn_and_dl850

def analyze_file(sn, sudden_change):
    dl850 = sn_and_dl850.loc[sn_and_dl850["SN"] == sn, "DL850"].values[0]
    keyence = sn_and_dl850.loc[sn_and_dl850["SN"] == sn, "keyence"].values[0]
    # パスを組み立て
    irmp_path = os.path.join(BASE_DIR, "DL850", f"{int(dl850):04d}.CSV")  # DL850のCSVファイル
    btheta_path = os.path.join(BASE_DIR,"keyence",f"00${int(keyence)}.csv") # keyenceのファイル
    btheta_path2 = os.path.join(BASE_DIR, "1chmag", f"mag{int(sn):05d}.csv")  # 1chmagのファイル
    cnv_path = os.path.join(BASE_DIR, "100k", f"cnv{int(sn):05d}.csv")

    # 元の関数を呼び出し
    return analyze_file_contents(irmp_path, btheta_path, btheta_path2, cnv_path, sudden_change)

def analyze_file_contents(data_Irmp, data_Btheta, data_Btheta2, data_cnv, sudden_change):

    def data_org(data_Irmp, data_Btheta): #データを整理する関数 (DL850のIrmp, 1chmagのBtheta専用)
        data_Irmp = pd.read_csv(data_Irmp, skiprows=16)
        data_Btheta = pd.read_csv(data_Btheta, encoding='cp932',skiprows=102,header=None)
        data_Btheta = data_Btheta.iloc[:20000]
        data_Irmp, data_Btheta = data_Irmp.dropna(axis=1, how='all'), data_Btheta.dropna(axis=1, how='all')
        Btheta = data_Btheta.iloc[:, 2].astype(float)
        time_Btheta = data_Btheta.iloc[:, 1].astype(float) * 1e-6
        time_Btheta -= time_Btheta.iloc[0]
        Irmp = data_Irmp.iloc[:, 1].astype(float)
        time_Irmp = np.arange(len(Irmp)) * 1e-6
        return Irmp, Btheta, time_Irmp, time_Btheta

    def compute_fft(signal, time_array, center_time): #振幅比と位相差用のFFT関数で窓関数までかけてる
        center_time = center_time *1e-3 #msをsに変換
        dt = (time_array[1] - time_array[0])
        idx_center = np.where(time_array >= center_time)[0][0]
        start_idx = idx_center - N
        segment = signal[start_idx:idx_center].values
        
        window = np.hanning(N)
        windowed = segment * window
        acf = N / np.sum(window)  # 窓補正
        
        fft_result = np.fft.fft(windowed)
        fft_half = fft_result[:N//2]
        
        freq = np.fft.fftfreq(N, d=dt)[:N//2]
        amp = acf * (2/N) * np.abs(fft_half)
        phase = np.angle(fft_half)
        phase = phase * 180/np.pi
        return freq, amp, phase, fft_half

    def summarize_qa(btheta_path, sudden_change):
        df = pd.read_csv(btheta_path)
        df["time"] = df["time(ms)"] * 1e-3
        sudden_change = sudden_change * 1e-3
        time = df[df["time"] < sudden_change]
        subset = time.tail(N)
        q_mean = subset["q"].mean()
        return q_mean
    
    def Vloop_aaa(data_cnv, sudden_change):
        df = pd.read_csv(data_cnv)
        df["time"] = df["time(ms)"] * 1e-3
        time = df[df["time"] < sudden_change]
        subset = time.tail(N)
        Vloop = subset["Vloop(V)"].mean()
        return Vloop
    
    def compute_coherence_raw(Irmp, Btheta, time_I, time_B, sudden_change):
        sudden_s = sudden_change * 1e-3
        idx_I = np.where(time_I >= sudden_s)[0][0]
        idx_B = np.where(time_B >= sudden_s)[0][0]

        seg_I = Irmp[idx_I-N:idx_I]
        seg_B = Btheta[idx_B-N:idx_B]

        fs = 1 / (time_I[1] - time_I[0])

        freqs, coh = signal.coherence(seg_I, seg_B, fs=fs, nperseg=N_coh, noverlap=N_coh//2, window='hann')
        return freqs, coh

    #データの整理
    Irmp, Btheta, time_Irmp, time_Btheta = data_org(data_Irmp, data_Btheta)
    #FFT変換(位相差と振幅比計算)
    freq_I, amp_I, phase_I, fft_half_I = compute_fft(Irmp, time_Irmp, sudden_change)
    freq_B, amp_B, phase_B, fft_half_B = compute_fft(Btheta, time_Btheta, sudden_change)
    #位相差[°]
    phase_diff = phase_B - phase_I
    #振幅比
    amp_ratio = amp_B / amp_I
    #FFT計算(コヒーレンス計算)
    freq_c, coherence = compute_coherence_raw(Irmp, Btheta, time_Irmp, time_Btheta, sudden_change)
    #安全係数の要約特徴量を取り出す
    q_mean = summarize_qa(data_Btheta2, sudden_change)#########################
    Vloop = Vloop_aaa(data_cnv, sudden_change)
    return phase_diff, amp_ratio, coherence, q_mean, Vloop, freq_I, freq_c##########################

def augment_no_collapse_data(all_df):
    all_df["augmented"] = 0

    augmented_rows = []

    for idx, row in all_df.iterrows():
        if row["valid"] != 0:
            continue
        sn = row["SN"]
        frmp = row["frmp"]
        sudden_original = row["sudden_change"]

        sudden_new = sudden_original - 1  # ms のまま引く
        year = str(int(row["year"]))
        date = f"{int(row['date']):04d}"
        BASE_DIR = f"/Users/tanabeeito/Desktop/卒業研究/{year}/{date}"
        logfile_path = f"{BASE_DIR}/{date}実験ログ.xlsx"
        if year == "2023":
            sn_and_dl850_temp = file_list_2023(logfile_path)
        else:
            sn_and_dl850_temp = file_list_2024(logfile_path)
        try:
            dl850 = sn_and_dl850_temp.loc[sn_and_dl850_temp["SN"] == sn, "DL850"].values[0]
            keyence = sn_and_dl850_temp.loc[sn_and_dl850_temp["SN"] == sn, "keyence"].values[0]
        except:
            continue
        irmp_path = os.path.join(BASE_DIR, "DL850", f"{int(dl850):04d}.CSV")
        btheta_path2 = os.path.join(BASE_DIR, "1chmag", f"mag{int(sn):05d}.csv")
        btheta_path = os.path.join(BASE_DIR,"keyence",f"00${int(keyence)}.csv")
        cnv_path = os.path.join(BASE_DIR, "100k", f"cnv{int(sn):05d}.csv")
        try:
            phase_diff, amp_ratio, coherence, q_mean, Vloop, freq_I, freq_c = analyze_file_contents(##########################
                irmp_path, btheta_path, btheta_path2, cnv_path, sudden_new
            )
        except:
            continue
        try:
            idx_I = np.argmin(np.abs(freq_I - frmp))
            idx_c = np.argmin(np.abs(freq_c - frmp))
        except:
            continue
        new_row = row.copy()
        new_row["sudden_change"] = sudden_new
        new_row["phase"] = phase_diff[idx_I]
        new_row["amp"] = amp_ratio[idx_I]
        new_row["coherence"] = coherence[idx_c]
        new_row["q_mean"] = q_mean######################
        new_row["Vloop"] = Vloop
        new_row["augmented"] = 1  # 追加データ

        augmented_rows.append(new_row)

    if augmented_rows:
        all_df = pd.concat([all_df, pd.DataFrame(augmented_rows)], ignore_index=True)

    return all_df

all_years = {
    #"2023": ["0829", "0830", "0831", "0906", "0907", "0908", "0913", "0914", "0915", "0920", "0921", "0922"],
    "2024": ["0823", "0829", "0830", "0904", "0905", "0918", "0919", "0920"]
}
results_all = {}
for year, dates in all_years.items():

    results = {}
    for date in dates:
        BASE_DIR = f"/Users/tanabeeito/Desktop/卒業研究/{year}/{date}"
        logfile_path = f"{BASE_DIR}/{date}実験ログ.xlsx"

        try:
            # 年ごとに file_list を切り替え
            if year == "2023":
                sn_and_dl850 = file_list_2023(logfile_path)
            else:
                sn_and_dl850 = file_list_2024(logfile_path)
            for idx, row in sn_and_dl850.iterrows():
                sn, frmp = row["SN"], row["frmp"]
                sudden_change = row["sudden_change"]
                try:
                    phase_diff, amp_ratio, coherence, q_mean, Vloop, freq_I, freq_c = analyze_file(sn, sudden_change)###################
                    idx_I = np.argmin(np.abs(freq_I - frmp))
                    idx_c = np.argmin(np.abs(freq_c - frmp))

                    sn_and_dl850.at[idx, "phase"] = phase_diff[idx_I]
                    sn_and_dl850.at[idx, "amp"] = amp_ratio[idx_I]
                    sn_and_dl850.at[idx, "coherence"] = coherence[idx_c]
                    sn_and_dl850.at[idx, "q_mean"] = q_mean############################
                    sn_and_dl850.at[idx, "Vloop"] = Vloop
                except Exception as e:
                    pass
            results[date] = sn_and_dl850
        except:
            pass
    results_all[year] = results

all_list = []
for year, dates in results_all.items():
    for date, df in dates.items():
        df_copy = df.copy()
        df_copy["year"] = int(year)
        df_copy["date"] = int(date)
        all_list.append(df_copy)
all_df = pd.concat(all_list, ignore_index=True)
cols = ["year", "date"] + [c for c in all_df.columns if c not in ["year", "date"]]
all_df = all_df[cols]
all_df = augment_no_collapse_data(all_df)
all_df = all_df[(all_df["plasma"] != 0) & (all_df["Irmp"] != 0)]
N_STR = f"N={N}"
all_df.to_csv(f"/Users/tanabeeito/Desktop/卒業研究/result/Brarray_result/{N_STR}/result.csv", index=False)
print("a")