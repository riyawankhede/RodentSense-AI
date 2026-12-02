/* Stage 02: Automated Data Validation */

proc fedsql sessref=casauto;

    create table CASUSER.CICD_DATA_QA
    {options replace=true} as

    select
        count(*) as TOTAL_RECORDS,

        sum(case when RODENT_RISK is null
            or RODENT_RISK not in (0,1)
            then 1 else 0 end) as INVALID_TARGET,

        sum(case when _PARTIND_ is null
            or _PARTIND_ not in (0,1,2)
            then 1 else 0 end) as INVALID_PARTITION,

        sum(case when
            BOROUGH_BROOKLYN is null or
            BOROUGH_MANHATTAN is null or
            LATITUDE_NORM is null or
            LONGITUDE_NORM is null or
            YEAR_NORM is null or
            MONTH_COS is null or
            ZIP_FREQ_ENC is null or
            PROPERTY_HIST_RISK is null or
            PROPERTY_PREV_COUNT is null or
            PROPERTY_PREV_RAT_CASES is null or
            DAYS_SINCE_LAST_INSPECTION is null or
            PREVIOUS_RESULT is null
            then 1 else 0 end) as MISSING_INPUTS,

        sum(case when PROPERTY_HIST_RISK < 0
            or PROPERTY_HIST_RISK > 1
            or PROPERTY_PREV_COUNT < 0
            or PROPERTY_PREV_RAT_CASES < 0
            or PROPERTY_PREV_RAT_CASES >
               PROPERTY_PREV_COUNT
            or DAYS_SINCE_LAST_INSPECTION < 0
            or PREVIOUS_RESULT not in (-1,0,1)
            then 1 else 0 end) as INVALID_FEATURES

    from PUBLIC.RODENTSENSE_AI_V2;

quit;

/* Automated quality gate */

data WORK.CICD_VALIDATION_RESULT;

    set CASUSER.CICD_DATA_QA;

    length VALIDATION_STATUS $8;

    if TOTAL_RECORDS > 0
       and INVALID_TARGET = 0
       and INVALID_PARTITION = 0
       and MISSING_INPUTS = 0
       and INVALID_FEATURES = 0 then do;

        VALIDATION_STATUS = "PASSED";
        put "NOTE: CI/CD DATA VALIDATION PASSED.";

    end;

    else do;

        VALIDATION_STATUS = "FAILED";
        put "ERROR: CI/CD DATA VALIDATION FAILED.";
        abort cancel;

    end;

run;

proc print data=WORK.CICD_VALIDATION_RESULT
    noobs;
run;