#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# Specify encoding so strings can have special characters.
#

from __future__ import print_function
import sys
import os
from datetime import datetime, timedelta
import numpy as np

from RunData.RunData import RunData
import pandas as pd

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    import plotly.io as pio
 #   import chart_studio.plotly as charts

    pio.renderers.default = "browser"
    pio.templates.default = "plotly_white"

except ImportError:
    print("Sorry, but to make the nice plots, you really need a computer with 'plotly' installed.")
    sys.exit(1)

#############################################################################################
#  Globals to set conditions for display
#  These are useful so they also get defined when you import this file.
#############################################################################################
# total_days_in_proposed_run - The calandar days (NOT PAC DAYS) this run was scheduled for.

# This will be over written in main and filled with actual arguments.


class args:
    def __init__(self):
        self.debug = 1


total_days_in_proposed_run = 7*7
proposed_lumi_rate = 9.470415818323063e-05  # 1(pb s) = 0.09470415818323064 * 1/(nb s)
total_proposed_luminosity = proposed_lumi_rate * total_days_in_proposed_run * 24 * 3600 / 2
print(f"Total days expected in run= {total_days_in_proposed_run} = {total_days_in_proposed_run*24*3600} s")
print(f"Total proposed luminosity = {total_proposed_luminosity}")
Start_1pass_running = datetime(2021, 10, 19, 9, 0)
End_1pass_running = datetime(2021, 10, 25, 12, 0)


def hps_2021_target_properties():
    """ Returns the dictionary of dictionaries for target properties. """
    target_props = {
        'density': {     # Units: g/cm^2 = rho * thickness/ molar mass
            # rho = 19.3 g/cm^3 for Tungsten.
            # mmass = 183.84*u.gram/u.mol for Tungsten.
            'norm':     20.e-4*19.3/183.84,  # Value to normalize to.
            '8 um W':   8.e-4*19.3/183.84,
            '20 um W': 20.e-4*19.3/183.84
        },
        # 'attenuation': {
        # 'Empty': 36.556800,
        # 'empty': 36.556800,
        # 'Unknown': 36.556800,
        # '8 um W':  32.860550,
        # '20 um W': 27.330850
        #  },
        'attenuation': {     # Units: number
            'empty': 1,
            '8 um W':  1,
            '20 um W': 1
        },
        'color': {  # Plot color: r,g,b,a
            'norm': 'rgba(0,0,0,0)',
            '8 um W': 'rgba(20,80,255,0.8)',
            '20 um W': 'rgba(0,120,150,0.8)'
        },
    }

    return target_props



def compute_plot_runs(targets, run_config, date_min=None, date_max=None, data=None):
    '''This function selects the runs from data according to the target, run_configuration and date'''
    # print("Compute data for plots.")

    runs = data.All_Runs.loc[data.list_selected_runs(targets=targets, run_config=run_config,
                                                     date_min=date_min, date_max=date_max)].copy()

    starts = runs["start_time"]
    ends = runs["end_time"]
    runs["center"] = starts + (ends - starts) / 2
    runs["dt"] = [(run["end_time"] - run["start_time"]).total_seconds() * 999 for num, run, in
                       runs.iterrows()]
    runs["event_rate"] = [runs.loc[r, 'event_count'] / runs.loc[r, 'dt']
                               for r in runs.index]
    runs["hover"] = [f"Run: {r}<br />"
                     f"Trigger:{runs.loc[r, 'run_config']}<br />"
                     f"Start: {runs.loc[r, 'start_time']}<br />"
                     f"End: {runs.loc[r, 'end_time']}<br />"
                     f"DT:   {runs.loc[r, 'dt'] / 1000.:5.1f} s<br />"
                     f"NEvt: {runs.loc[r, 'event_count']:10,d}<br />"
                     f"Charge: {runs.loc[r, 'charge']:6.2f} mC <br />"
                     f"Lumi: {runs.loc[r, 'luminosity']:6.2f} 1/pb<br />"
                     f"<Rate>:{runs.loc[r, 'event_rate']:6.2f}kHz<br />"
                     for r in runs.index]
    if "beam_current_on" in runs.columns:
        # Average current while the beam was fully on (see RunData.beam_on_current), and how much of the run that was.
        runs["hover"] = [runs.loc[r, "hover"] +
                         f"<I> beam on: {runs.loc[r, 'beam_current_on']:5.1f} nA "
                         f"({100 * runs.loc[r, 'beam_on_fraction']:3.0f}% of run)<br />"
                         for r in runs.index]
    return runs, starts, ends

def used_triggers():
    Good_triggers = ['hps2021_NOSINGLES2_v2_2.cnf',
                          'hps2021_v1_2.cnf',
                          'hps2021_v2_2.cnf',
                          'hps2021_v2_3.cnf',
                          'hps2021_v2_4.cnf',
                          'hps_v2021_v2_0.cnf',
                          'hps_1.9_v2_3.cnf',
                          'hps_1.9_v2_4.cnf',
                          'hps_1.9_v2_5.cnf',
                          'hps_1.9_v2_6.cnf']

    Calibration_triggers = [ 'hps2021_v2_2_moller_only.cnf',
                                  'hps2021_v1_2_FEE.cnf',
                                  'hps2021_v2_2_30kHz_random.cnf',
                                  'hps2021_v2_1_30kHz_random.cnf',
                                  'hps2021_v2_2_moller_LowLumi.cnf',
                                  'hps_1.9_Random_30kHz_v2_3.cnf',
                                  'hps_1.9_Moller_v2_6.cnf',
                                  'hps2021_v2_3_SVT_WIRE_RUN.cnf',
                                  'hps2021_FEE_straight_v2_3.cnf',
                                  'hps2021_FEE_straight_v2_4.cnf'
                                  ]

    return Good_triggers, Calibration_triggers


def setup_rundata_structures(data, date_from=None, date_to=None):
    """Setup the data structures for parsing the databases."""
    data.Good_triggers, data.Calibration_triggers = used_triggers()

    data.Production_run_type = ["PROD77", "PROD77_PIN"]
    data.target_properties = hps_2021_target_properties()
    data.target_dens = data.target_properties['density']
    data.atten_dict = None  # target_props['attenuation']  # The corrections are already taken into account.
    data.Current_Channel = "scaler_calc1b"

    min_event_count = 10000000  # Runs with at least 10M events.
    #    start_time = datatime(2019, 7, 17, 0, 0)  # Very start of run
    if date_from is not None:
        start_time = datetime.strptime(date_from, '%Y,%m,%d')
    else:
        start_time = datetime(2021, 9, 9, 0, 0)

    if date_to is not None:
        end_time = datetime.strptime(date_to, '%Y,%m,%d')
    else:
        end_time = datetime(2021, 11, 5, 8, 11)
        # end_time = datetime.now()
        # end_time = end_time + timedelta(0, 0, -end_time.microsecond)  # Round down on end_time to a second
#    print("Fetching the data from {} to {}".format(start_time, end_time))
    data.get_runs(start_time, end_time, min_event_count)
    data.select_good_runs()


def setup_plot_structures(data):
    """Setup the plotting structures from the RunData structure in data.
    This is mostly done here and not in main() so that you can use these results from the ipython command line."""
    targets = '.*um W *'

    # Select runs into the different catagories.
    plot_runs1, starts1, ends1 = compute_plot_runs(targets=targets, run_config=data.Good_triggers,
                                                   date_max=Start_1pass_running, data=data)
    plot_runs2, starts2, ends2 = compute_plot_runs(targets=targets, run_config=data.Good_triggers,
                                                   date_min=End_1pass_running, data=data)

    plot_runs = pd.concat([plot_runs1, plot_runs2])
    starts = pd.concat([starts1, starts2])
    ends = pd.concat([ends1, ends2])

    plot_runs_1pass, starts_1pass, ends_1pass = compute_plot_runs(targets=targets, run_config=data.Good_triggers,
                                                                  date_min=Start_1pass_running,
                                                                  date_max=End_1pass_running, data=data)

    calib_runs, c_starts, c_ends = compute_plot_runs(targets='.*', run_config=data.Calibration_triggers, data=data)

    data.compute_cumulative_charge(targets, runs=plot_runs)  # Only the tungsten targets count.
    data.compute_cumulative_charge(targets, runs=plot_runs_1pass)  # Only the tungsten targets count.

    return plot_runs, starts, ends, calib_runs, c_starts, c_ends, plot_runs_1pass, starts_1pass, ends_1pass


# Mya channels for the SVT position. These are calc records in the HPS IOC that convert the motor read back
# (hps:svt_top:motor.RBV, hps:svt_bot:motor.RBV) into the position of the silicon edge in mm:
#   top = 8.6242 - 0.4509 * top_motor.RBV,    bot = -8.215 + 0.4227 * bot_motor.RBV
SVT_position_channels = {'svt_top_mm': 'hps:svt:top:si', 'svt_bot_mm': 'hps:svt:bot:si'}
# Nominal (physics) position of the SVT for the 2021 run, and the tolerance for being "at nominal", all in mm.
SVT_nominal_position = {'svt_top_mm': 0.5, 'svt_bot_mm': -0.5}
SVT_nominal_tolerance = 0.01


def write_svt_position_csv(data, filename, runs=None, tolerance=SVT_nominal_tolerance):
    """Write the SVT top and bottom position versus time for each run to a CSV file.
    Columns:
       run         - run number
       time        - absolute JLab local time (same convention as the RCDB start_time/end_time), written as
                     ISO 8601 "2021-10-01T01:03:42.848", so that Excel shows it in full as text.
       t_run_s     - seconds since the start of the run.
       svt_top_mm, svt_bot_mm - position of the top and bottom silicon edge [mm].
       at_nominal  - 1 if both top and bottom are within 'tolerance' mm of SVT_nominal_position, else 0.
    For each run, the first row is the position at the start of the run, followed by a row for every change of
    either the top or bottom position during the run, and a last row with the position at the end of the run.
    Each row is valid until the next row (step function), so the periods with at_nominal == 1 are the good data.
    Runs that were not at nominal for the whole run are listed at the end.
    Returns the DataFrame that was written."""
    if runs is None:
        runs = data.All_Runs.index

    frames = []
    off_nominal = []
    for run in runs:
        start = data.All_Runs.loc[run, 'start_time']
        end = data.All_Runs.loc[run, 'end_time']
        if pd.isna(start) or pd.isna(end):
            print(f"Run {run} has no start or end time, skipped.")
            continue
        merged = None
        for col, channel in SVT_position_channels.items():
            mdat = data.Mya.get(channel, start, end, run_number=run, prior=True)
            mdat = mdat[['ms', 'value']].rename(columns={'value': col})
            merged = mdat if merged is None else pd.merge_ordered(merged, mdat, on='ms', fill_method='ffill')
        merged = merged.drop_duplicates(subset='ms', keep='last').reset_index(drop=True)
        # Mya "ms" is the server wall-clock time stored as if it were UTC, so convert the run start/end the same way.
        start_ms = pd.Timestamp(start).value // 1_000_000
        end_ms = pd.Timestamp(end).value // 1_000_000
        merged = merged.loc[merged.ms <= end_ms]
        if len(merged) == 0:
            print(f"Run {run} has no SVT position data, skipped.")
            continue
        last = merged.iloc[-1:].copy()
        last['ms'] = end_ms
        merged = pd.concat([merged, last], ignore_index=True)    # Close the run with the values at the end.
        merged = merged.drop_duplicates(subset='ms', keep='last').reset_index(drop=True)  # Mya may have an end point.
        merged.insert(0, 'run', run)
        merged.insert(2, 't_run_s', (merged.ms - start_ms) / 1000.)
        nominal = np.ones(len(merged), dtype=bool)
        for col, nom in SVT_nominal_position.items():
            nominal &= (merged[col] - nom).abs().to_numpy() <= tolerance
        merged['at_nominal'] = nominal.astype(int)
        frames.append(merged)

        # Time not at nominal: each row is valid until the next row.
        duration = np.diff(merged.ms.to_numpy()) / 1000.
        t_off = duration[~nominal[:-1]].sum()
        if t_off > 0 or not nominal[-1]:
            off_nominal.append((run, t_off, (end_ms - start_ms) / 1000.))

    if len(frames) == 0:
        print("No SVT position data found, no CSV file written.")
        return None

    out = pd.concat(frames, ignore_index=True)
    out.insert(1, 'time', pd.to_datetime(out.ms, unit='ms').dt.strftime('%Y-%m-%dT%H:%M:%S.%f').str[:-3])
    out = out.drop(columns='ms')
    out.to_csv(filename, index=False, float_format='%.4f')
    print(f"Wrote SVT position for {len(frames)} runs ({len(out)} rows) to {filename}")
    nom_str = ", ".join(f"{k} = {v}" for k, v in SVT_nominal_position.items())
    if len(off_nominal):
        print(f"Runs where the SVT was not at nominal ({nom_str}, +/- {tolerance} mm) for part or all of the run:")
        print("   run   off-nominal[s]   run length[s]   off-nominal[%]")
        for run, t_off, t_run in off_nominal:
            print(f"  {run:5d}  {t_off:14.1f}  {t_run:14.1f}  {100 * t_off / t_run if t_run > 0 else 100:14.1f}")
    else:
        print(f"The SVT was at nominal ({nom_str}, +/- {tolerance} mm) for all of these runs.")
    return out


def main(argv=None):
    import argparse
    global args

    if argv is None:
        argv = sys.argv
    else:
        argv = argv.split()
        argv.insert(0, sys.argv[0])  # add the program name.

    parser = argparse.ArgumentParser(
        description="""Make a plot, an excel spreadsheet and/or an sqlite3 database for the HPS Run 2019
        conditions from the RCDB and MYA.""",
        epilog="""
        For more info, read the script ^_^, or email maurik@physics.unh.edu.""")

    parser.add_argument('-d', '--debug', action="count", help="Be more verbose if possible. ", default=0)
    parser.add_argument('-N', '--nocache', action="store_true", help="Do not use a sqlite3 cache")
    parser.add_argument('-p', '--plot', action="store_true", help="Create the plotly plots.")
    parser.add_argument('-l', '--live', action="store_true", help="Show the live plotly plot.")
    parser.add_argument('-e', '--excel', action="store_true", help="Create the Excel table of the data")
    parser.add_argument('-c', '--charge', action="store_true", help="Make a plot of charge not luminosity.")
#    parser.add_argument('-C', '--chart', action="store_true", help="Put plot on plotly charts website.")
    parser.add_argument('-f', '--date_from', type=str, help="Plot from date, eg '2021,07,03' ", default=None)
    parser.add_argument('-t', '--date_to', type=str, help="Plot to date, eg '2022,11,22' ", default=None)
    parser.add_argument('-s', '--svt', type=str, metavar="FILE.csv", default=None,
                        help="Write the SVT position versus time for each run to a CSV file.")

    args = parser.parse_args(argv[1:])

    hostname = os.uname()[1]
    if hostname.find('clon') >= 0 or hostname.find('ifarm') >= 0 or hostname.find('jlab.org') >= 0:
        #
        # For JLAB setup the place we can find the RCDB
        #
        at_jlab = True
    else:
        at_jlab = False

    data = None
    if not args.nocache:
        data = RunData(cache_file="HPS_run_cache.sqlite3", i_am_at_jlab=at_jlab)
    else:
        data = RunData(cache_file="", sqlcache=False, i_am_at_jlab=at_jlab)

    data.debug = args.debug

    setup_rundata_structures(data, args.date_from, args.date_to)

    if args.svt is not None:
        write_svt_position_csv(data, args.svt)
        if not (args.plot or args.live or args.excel):
            return 0   # Nothing else was requested, skip the charge computation.

    plot_runs, starts, ends, calib_runs, c_starts, c_ends, plot_runs_1pass, starts_1pass, ends_1pass = \
        setup_plot_structures(data)

    if args.excel:
        if args.date_from is not None:
            start_time = datetime.strptime(args.date_from, '%Y,%m,%d')
        else:
            start_time = datetime(2021, 9, 9, 0, 0)

        if args.date_to is not None:
            end_time = datetime.strptime(args.date_to, '%Y,%m,%d')
        else:
            end_time = datetime(2021, 11, 5, 8, 11)

        print(f"Write new Excel table for all runs from {start_time} to {end_time}")
        # runs = data.All_Runs.loc[data.list_selected_runs(targets='.*um W *', run_config=data.Good_triggers,
        #                                                  date_min=start_time, date_max=end_time)]
        # data.compute_cumulative_charge('.*um W *', runs=runs)
        excel_data = pd.concat([plot_runs, plot_runs_1pass])
        excel_data.sort_index(inplace=True)
        print(excel_data.keys())
        columns = ['start_time', 'end_time', 'target', 'run_config', 'selected', 'event_count',
                   'megabyte_count', 'evio_files_count',
                   'sum_event_count', 'B_DAQ_HPS:TS:livetime', 'charge', 'sum_charge', 'luminosity', 'sum_lumi',
                   'beam_current_on', 'beam_on_fraction', 'beam_on_time',
                   'operators', 'user_comment']
        for c in list(columns):  # Iterate over a copy, since we remove items from columns.
            if c not in excel_data.keys():
                print(f"{c} is not available.")
                columns.remove(c)
        excel_data.to_excel("HPSRun2021_progress.xlsx", columns=columns)

    #    print(data.All_Runs.to_string(columns=['start_time','end_time','target','run_config','selected','event_count','charge','user_comment']))
    #    data.All_Runs.to_latex("hps_run_table.latex",columns=['start_time','end_time','target','run_config','selected','event_count','charge','operators','user_comment'])

    if args.plot:
        sumcharge = plot_runs.loc[:, "sum_charge"]
        sumlumi = plot_runs.loc[:, "sum_lumi"]
        if len(starts) and len(ends):
            plot_sumcharge_t = [starts.iloc[0], ends.iloc[0]]
            plot_sumcharge_v = [0, sumcharge.iloc[0]]
            plot_sumlumi = [0, sumlumi.iloc[0]]
        else:
            plot_sumcharge_t = [0, 0]
            plot_sumcharge_v = [0, 0]
            plot_sumlumi = [0, 0]

        for i in range(1, len(sumcharge)):
            plot_sumcharge_t.append(starts.iloc[i])
            plot_sumcharge_t.append(ends.iloc[i])
            plot_sumcharge_v.append(sumcharge.iloc[i - 1])
            plot_sumcharge_v.append(sumcharge.iloc[i])
            plot_sumlumi.append(sumlumi.iloc[i-1])
            plot_sumlumi.append(sumlumi.iloc[i])

        if 'sum_charge_norm' in plot_runs.keys():
            sumcharge_norm = plot_runs.loc[:, "sum_charge_norm"]
            plot_sumcharge_norm_t = [starts.iloc[0], ends.iloc[0]]
            plot_sumcharge_norm_v = [0, sumcharge_norm.iloc[0]]
        else:
            sumcharge_norm = [0]
            plot_sumcharge_norm_t = [0, 0]
            plot_sumcharge_norm_v = [0, 0]

        for i in range(1, len(sumcharge_norm)):
            plot_sumcharge_norm_t.append(starts.iloc[i])
            plot_sumcharge_norm_t.append(ends.iloc[i])
            plot_sumcharge_norm_v.append(sumcharge_norm.iloc[i - 1])
            plot_sumcharge_norm_v.append(sumcharge_norm.iloc[i])

        plot_sumcharge_target_t = {}
        plot_sumcharge_target_v = {}

        if "sum_charge_targ" in plot_runs.keys():
            for t in data.target_dens:
                sumch = plot_runs.loc[plot_runs["target"] == t, "sum_charge_targ"]
                sumlum = plot_runs.loc[plot_runs["target"] == t, "sum_charge_targ"]
                st = plot_runs.loc[plot_runs["target"] == t, "start_time"]
                en = plot_runs.loc[plot_runs["target"] == t, "end_time"]

                if len(sumch) > 0:  # Was 'len(sumch > 3)', which is the same as len(sumch) > 0.
                    plot_sumcharge_target_t[t] = [starts.iloc[0], st.iloc[0], en.iloc[0]]
                    plot_sumcharge_target_v[t] = [0, 0, sumch.iloc[0]]
                    for i in range(1, len(sumch)):
                        plot_sumcharge_target_t[t].append(st.iloc[i])
                        plot_sumcharge_target_t[t].append(en.iloc[i])
                        plot_sumcharge_target_v[t].append(sumch.iloc[i - 1])
                        plot_sumcharge_target_v[t].append(sumch.iloc[i])
                    plot_sumcharge_target_t[t].append(ends.iloc[-1])
                    plot_sumcharge_target_v[t].append(sumch.iloc[-1])

        print("Build Plots.")
        fig = make_subplots(specs=[[{"secondary_y": True}]])

        targ_cols = {
            '4 um W': 'rgba(255,100,255,0.8)',
            '8 um W': 'rgba(20,80,255,0.8)',
            '15 um W': 'rgba(0,255,255,0.8)',
            '20 um W': 'rgba(0,120,150,0.8)'
        }

        for targ in targ_cols:
            runs = plot_runs.target.str.contains(targ)
            fig.add_trace(
                go.Bar(x=plot_runs.loc[runs, 'center'],
                       y=plot_runs.loc[runs, 'event_rate'],
                       width=plot_runs.loc[runs, 'dt'],
                       hovertext=plot_runs.loc[runs, 'hover'],
                       name="run with " + targ,
                       marker=dict(color=targ_cols[targ])
                       ),
                secondary_y=False, )

        if len(plot_runs_1pass) > 0:
            fig.add_trace(
                go.Bar(x=plot_runs_1pass.center,
                       y=plot_runs_1pass.event_rate,
                       width=plot_runs_1pass.dt,
                       hovertext=plot_runs_1pass.hover,
                       name="1 Pass production runs",
                       marker=dict(color='rgba(130, 130, 100, 0.8)')
                       ),
                secondary_y=False, )

        fig.add_trace(
            go.Bar(x=calib_runs['center'],
                   y=calib_runs['event_rate'],
                   width=calib_runs['dt'],
                   hovertext=calib_runs['hover'],
                   name="Calibration runs",
                   marker=dict(color='rgba(150,150,150,0.5)')
                   ),
            secondary_y=False, )

        if args.charge:
            fig.add_trace(
                go.Scatter(x=plot_sumcharge_t,
                           y=plot_sumcharge_v,
                           line=dict(color='#B09090', width=3),
                           name="Total Charge Live"),
                secondary_y=True)

            fig.add_trace(
                go.Scatter(x=plot_sumcharge_norm_t,
                           y=plot_sumcharge_norm_v,
                           line=dict(color='red', width=3),
                           name="Tot Charge * targ thick/20 µm"),
                secondary_y=True)

            if "sum_charge_targ" in plot_runs.keys():
                t = '8 um W'
                if t in plot_sumcharge_target_t:
                    fig.add_trace(
                        go.Scatter(x=plot_sumcharge_target_t[t],
                                   y=plot_sumcharge_target_v[t],
                                   line=dict(color='#990000', width=2),
                                   name="Charge on 8 µm W"),
                        secondary_y=True)

                t = '20 um W'
                if t in plot_sumcharge_target_t:
                    fig.add_trace(
                        go.Scatter(x=plot_sumcharge_target_t[t],
                                   y=plot_sumcharge_target_v[t],
                                   line=dict(color='#009940', width=3),
                                   name="Charge on 20 µm W"),
                        secondary_y=True)

            proposed_charge = (ends.iloc[-1] - starts.iloc[0]).total_seconds() * 120.e-6 * 0.5
            fig.add_trace(
                go.Scatter(x=[starts.iloc[0], ends.iloc[-1]],
                           y=[0, proposed_charge],
                           line=dict(color='#88FF99', width=2),
                           name="120nA on 20µm W 50% up"),
                secondary_y=True
            )

#################################################################################################################
#                     Luminosity
#################################################################################################################
        else:
            if len(starts):
                fig.add_trace(
                    go.Scatter(x=plot_sumcharge_t,
                               y=plot_sumlumi,
                               line=dict(color='#FF3030', width=3),
                               name="Luminosity Live"),
                    secondary_y=True)

                # starts_lumi = starts.copy()
                ends_lumi = ends.copy()
                end_time_proposed_run = starts.iloc[0] + timedelta(days=total_days_in_proposed_run)
                num_runs_before_eight_week_end = np.count_nonzero(ends_lumi < end_time_proposed_run)  # Drop the last run
                # print(f"Run end: {end_time_proposed_run} has {num_runs_before_eight_week_end} runs.")
                proposed_lumi_rate = 9.470415818323063e-05 # 1/(pb s) = 0.09470415818323064 * 1/(nb s)
                proposed_lumi = [0] + [(ends_lumi.iloc[i] - starts.iloc[0]).total_seconds() * proposed_lumi_rate * 0.5
                                       for i in range(num_runs_before_eight_week_end) ] # len(ends)

                # The last run completed proposed run time but kept going.
                if ends_lumi.iloc[num_runs_before_eight_week_end-1] > end_time_proposed_run:
                    print(f"Fixing at index {num_runs_before_eight_week_end} of {len(ends_lumi)} ")
                    # proposed_lumi[num_runs_before_eight_week_end] = total_proposed_luminosity
                    ends_lumi = pd.concat([ends_lumi, ends_lumi.iloc[-1:]])   # Duplicate last value
                    ends_lumi.iloc[num_runs_before_eight_week_end] = end_time_proposed_run
                    proposed_lumi += [total_proposed_luminosity]        # Add another value at the end.
                    print(ends_lumi.iloc[-5:])

                if len(ends) > num_runs_before_eight_week_end:
                    # Extend the curve for runs past the proposed end of run, i.e for the extension time.
                    proposed_lumi += [ total_proposed_luminosity for i
                                       in range(num_runs_before_eight_week_end, len(ends)) ]

                fig.add_trace(
                    go.Scatter(x=[starts.iloc[0]] + [ends_lumi.iloc[i] for i in range(len(ends_lumi))],
    #                           y=[0, proposed_lumi],
                               y=proposed_lumi,
                               line=dict(color='#FFC030', width=3),
                               name="120nA on 20µm W 50% up"),
                               secondary_y=True)

                fig.add_trace(
                    go.Scatter(x=[ends.iloc[-1],ends.iloc[-1]],
                               y=[plot_sumlumi[-1],plot_sumlumi[-1]],
                               line=dict(color='#FF0000', width=1),
                               name=f"Int. Lumi. = {plot_sumlumi[-1]:4.1f} /pb = "
                                    f"{100*plot_sumlumi[-1]/200.:3.1f}% of 200 1/pb."),
                               secondary_y=True)

                fig.update_yaxes(title_text="<b>Integrated Luminosity (1/pb)</b>",
                                 title_font=dict(size=22),
                                 range=[0, 1.05 * max(proposed_lumi[-1], plot_sumlumi[-1])],
                                 secondary_y=True,
                                 tickfont=dict(size=18)
                                 )

        # a_index = []
        # a_x = []
        # a_y = []
        # a_text = []
        # a_ax = []
        # a_ay = []
        #
        # a_annot = []
        # for i in range(len(a_x)):
        #     a_annot.append(
        #         go.layout.Annotation(
        #             x=a_x[i],
        #             y=a_y[i],
        #             xref="x",
        #             yref="y2",
        #             text=a_text[i],
        #             showarrow=True,
        #             arrowhead=2,
        #             arrowsize=1,
        #             arrowwidth=2,
        #             arrowcolor="#505050",
        #             ax=a_ax[i],
        #             ay=a_ay[i],
        #             font={
        #                 "family": "Times",
        #                 "size": 10,
        #                 "color": "#0040C0"
        #             }
        #         )
        #     )

        # fig.update_layout(
        #    annotations=a_annot + []
        # )

        # Set x-axis title
        fig.update_layout(
            title=go.layout.Title(
                text="HPS Run 2021 Progress",
                yanchor="top",
                y=0.95,
                xanchor="left",
                x=0.40,
                font=dict(size=24)),
            legend=dict(
                x=0.02,
                y=1.15,
                bgcolor="rgba(250,250,250,0.80)",
                font=dict(
                    size=14
                ),
            )
        )

        # Set y-axes titles
        fig.update_yaxes(
            title_text="<b>Event rate kHz</b>",
            title_font=dict(size=22),
            secondary_y=False,
            tickfont=dict(size=18),
            range = [0, 35.]
        )

        if args.charge:
            fig.update_yaxes(title_text="<b>Accumulated Charge (mC)</b>",
                             title_font=dict(size=22),
                             range=[0, max(proposed_charge,plot_sumcharge_v[-1])],
                             secondary_y=True,
                             tickfont=dict(size=18)
                             )

        fig.update_xaxes(
            title_text="Date",
            title_font=dict(size=22),
            tickfont=dict(size=18),
        )

        print("Show plots.")
        fig.write_image("HPSRun2021_progress.pdf", width=2048, height=900)
        fig.write_image("HPSRun2021_progress.png", width=2048, height=900)
        fig.write_html("HPSRun2021_progress.html")
    #    if args.chart:
    #         charts.plot(fig, filename = 'Run2021_edit', width=2048, height=900, auto_open=True)
        if args.live:
            fig.show(width=2048, height=900)  # width=1024,height=768


if __name__ == "__main__":
    sys.exit(main())
else:
    print("HPSRun2021.py is being imported, not executed.")
    dat = RunData(cache_file="HPS_run_2021.sqlite3", i_am_at_jlab=False)
    setup_rundata_structures(dat)