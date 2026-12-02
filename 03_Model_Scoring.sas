/* Stage 03: Automated Model Scoring */

/* Check that data validation passed */
data _null_;
    if not exist("WORK.CICD_VALIDATION_RESULT") then do;
        put "ERROR: Data validation result unavailable.";
        abort cancel;
    end;
run;

data _null_;
    set WORK.CICD_VALIDATION_RESULT;

    if VALIDATION_STATUS ne "PASSED" then do;
        put "ERROR: Scoring blocked by quality gate.";
        abort cancel;
    end;
run;

/* Score using the existing champion model */
proc astore;

    score data=PUBLIC.RODENTSENSE_AI_V2
        rstore=CASUSER.RODENT_CHAMPION_AST
        out=CASUSER.CICD_SCORED
        copyvars=(_ALL_);

run;
quit;