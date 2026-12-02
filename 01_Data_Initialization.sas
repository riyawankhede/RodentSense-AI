/* RodentSense AI - CI/CD Pipeline */
/* Stage 01: Data Initialization */

/* Establish CAS connection */
cas casauto;
caslib _all_ assign;

/* Load the existing champion model */
proc casutil;
    load casdata="_653S7YFFQYRA9TFBAPSYG1BR5_AST.sashdat"
        incaslib="Models"
        outcaslib="CASUSER"
        casout="RODENT_CHAMPION_AST"
        replace;
quit;

/* Verify input dataset and champion model */
proc cas;

    table.tableInfo /
        caslib="Public",
        name="RODENTSENSE_AI_V2";

    table.tableInfo /
        caslib="CASUSER",
        name="RODENT_CHAMPION_AST";

quit;