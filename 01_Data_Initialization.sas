/* Stage 01: Data Initialization */

options obs=max nosyntaxcheck;

/* Reconnect to the working CAS session */
cas rodenttest;

/* Assign required libraries */
libname CASUSER cas sessref=rodenttest caslib="CASUSER";
libname PUBLIC cas sessref=rodenttest caslib="Public";

/* Clear old validation results */
proc datasets library=WORK nolist;
    delete CICD_VALIDATION_RESULT
           CICD_PREDICTION_QA
           CICD_PERFORMANCE_REPORT;
quit;

/* Load champion model */
proc casutil sessref=rodenttest;
    load casdata="_653S7YFFQYRA9TFBAPSYG1BR5_AST.sashdat"
        incaslib="Models"
        outcaslib="CASUSER"
        casout="RODENT_CHAMPION_AST"
        replace;
quit;

/* Verify dataset and model */
proc cas;
    session rodenttest;

    table.tableInfo /
        caslib="Public",
        name="RODENTSENSE_AI_V2";

    table.tableInfo /
        caslib="CASUSER",
        name="RODENT_CHAMPION_AST";

quit;