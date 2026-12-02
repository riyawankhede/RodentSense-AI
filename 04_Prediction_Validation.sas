/* Stage 04: Automated Prediction Validation */

/* Check prediction quality */

proc fedsql sessref=casauto;

    create table CASUSER.CICD_SCORE_QA
    {options replace=true} as

    select
        count(*) as TOTAL_RECORDS,

        sum(case when P_RODENT_RISK1 is null
            or P_RODENT_RISK0 is null
            then 1 else 0 end) as MISSING_SCORES,

        sum(case when P_RODENT_RISK1 < 0
            or P_RODENT_RISK1 > 1
            or P_RODENT_RISK0 < 0
            or P_RODENT_RISK0 > 1
            then 1 else 0 end) as INVALID_SCORES,

        sum(case when
            abs(P_RODENT_RISK1 +
                P_RODENT_RISK0 - 1) > 0.000001
            then 1 else 0 end) as INVALID_SCORE_SUM,

        sum(case when P_RODENT_RISK1 >= 0.39
            then 1 else 0 end) as HIGH_RISK,

        sum(case when P_RODENT_RISK1 < 0.39
            then 1 else 0 end) as LOW_RISK,

        min(P_RODENT_RISK1) as MIN_SCORE,
        max(P_RODENT_RISK1) as MAX_SCORE

    from CASUSER.CICD_SCORED;

quit;


/* Automated prediction quality gate */

data WORK.CICD_PREDICTION_QA;

    merge CASUSER.CICD_SCORE_QA
          CASUSER.CICD_DATA_QA
          (keep=TOTAL_RECORDS
           rename=(TOTAL_RECORDS=INPUT_RECORDS));

    length VALIDATION_STATUS $8;

    if TOTAL_RECORDS > 0
       and TOTAL_RECORDS = INPUT_RECORDS
       and MISSING_SCORES = 0
       and INVALID_SCORES = 0
       and INVALID_SCORE_SUM = 0
       and HIGH_RISK + LOW_RISK = TOTAL_RECORDS
       then do;

        VALIDATION_STATUS = "PASSED";
        put "NOTE: PREDICTION VALIDATION PASSED.";

    end;

    else do;

        VALIDATION_STATUS = "FAILED";
        put "ERROR: PREDICTION VALIDATION FAILED.";
        abort cancel;

    end;

run;


/* Display validation results */

proc print data=WORK.CICD_PREDICTION_QA noobs;
run;


/* Apply optimized classification threshold */

data CASUSER.CICD_PREDICTIONS;

    set CASUSER.CICD_SCORED;

    length RISK_LEVEL $12;

    RISK_SCORE = P_RODENT_RISK1;

    RISK_PREDICTION = (RISK_SCORE >= 0.39);

    if RISK_PREDICTION = 1 then
        RISK_LEVEL = "HIGH RISK";
    else
        RISK_LEVEL = "LOW RISK";

    EM_EVENTPROBABILITY = P_RODENT_RISK1;

    EM_PROBABILITY = max(P_RODENT_RISK0,
                         P_RODENT_RISK1);

run;