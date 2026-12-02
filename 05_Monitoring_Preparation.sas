/* Stage 05: Monitoring Data Preparation */

/* Verify prediction validation */

data _null_;
    if not exist("WORK.CICD_PREDICTION_QA") then do;
        put "ERROR: Prediction validation unavailable.";
        abort cancel;
    end;
run;

data _null_;
    set WORK.CICD_PREDICTION_QA;

    if VALIDATION_STATUS ne "PASSED" then do;
        put "ERROR: Monitoring preparation blocked.";
        abort cancel;
    end;
run;


/* Generate period-wise monitoring tables */

data CASUSER.CICD_PERF_1
     CASUSER.CICD_PERF_2
     CASUSER.CICD_PERF_3
     CASUSER.CICD_PERF_4;

    set CASUSER.CICD_PREDICTIONS;

    INSPECTION_YEAR = year(INSPECTION_DAY);

    if INSPECTION_YEAR >= 2009 and
       INSPECTION_YEAR <= 2016 then
        output CASUSER.CICD_PERF_1;

    else if INSPECTION_YEAR = 2017 then
        output CASUSER.CICD_PERF_2;

    else if INSPECTION_YEAR = 2018 then
        output CASUSER.CICD_PERF_3;

    else if INSPECTION_YEAR = 2019 then
        output CASUSER.CICD_PERF_4;

run;


/* Generate automated performance summary */

proc fedsql sessref=casauto;

    create table CASUSER.CICD_METRICS
    {options replace=true} as

    select
        _PARTIND_,
        count(*) as TOTAL_RECORDS,

        sum(case when RODENT_RISK=1
            and RISK_PREDICTION=1
            then 1 else 0 end) as TP,

        sum(case when RODENT_RISK=0
            and RISK_PREDICTION=0
            then 1 else 0 end) as TN,

        sum(case when RODENT_RISK=0
            and RISK_PREDICTION=1
            then 1 else 0 end) as FP,

        sum(case when RODENT_RISK=1
            and RISK_PREDICTION=0
            then 1 else 0 end) as FN

    from CASUSER.CICD_PREDICTIONS
    group by _PARTIND_;

quit;


/* Calculate performance metrics */

data WORK.CICD_PERFORMANCE_REPORT;

    set CASUSER.CICD_METRICS;

    ACCURACY = (TP+TN)/TOTAL_RECORDS;

    if TP+FP > 0 then
        PRECISION = TP/(TP+FP);

    if TP+FN > 0 then
        RECALL = TP/(TP+FN);

    if TN+FP > 0 then
        SPECIFICITY = TN/(TN+FP);

    if 2*TP+FP+FN > 0 then
        F1_SCORE = 2*TP/(2*TP+FP+FN);

    format ACCURACY PRECISION RECALL
           SPECIFICITY F1_SCORE percent8.2;

run;

proc print data=WORK.CICD_PERFORMANCE_REPORT
    noobs;
run;