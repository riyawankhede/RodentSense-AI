"""Page 4: Model Registry & Versioning — Dynamic MLflow & SAS MAS governance."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import (
    ASTORE_PATH,
    EXPECTED_ASTORE_SHA256,
    EXPECTED_ASTORE_SIZE,
    MLFLOW_TRACKING_URI,
    SAS_MAS_MODULE_ID,
    SAS_MAS_MODULE_NAME,
    SAS_MAS_VERSION_DISPLAY,
    SAS_MODEL_VERSION,
    is_hosted_cloud_mode,
)
from services.model_registry import ModelRegistryService
from services.sas_api import SASModelClient
from views import render_kpi_card


def render_registry_page() -> None:
    """Render Page 4: Model Registry and Versioning."""
    st.markdown(
        """
        <div class="rs-hero">
            <span class="rs-badge rs-badge-teal">DYNAMIC MODEL GOVERNANCE</span>
            <h1>MLflow Model Registry & Versioning</h1>
            <p>Live connection to the MLflow Model Registry, cryptographic SAS ASTORE artifact verification, and independent deployed SAS MAS scoring verification.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    top_l, top_r = st.columns([3.4, 1.0])
    with top_r:
        refresh_clicked = st.button(
            "Refresh Registry", type="primary", use_container_width=True
        )

    if refresh_clicked or "registry_snapshot" not in st.session_state:
        with st.spinner("Querying MLflow Model Registry & verifying local ASTORE checksum..."):
            st.session_state["registry_snapshot"] = ModelRegistryService().get_registry_snapshot()
            st.session_state["registry_mas_status"] = SASModelClient().get_module_metadata()

    snap = st.session_state["registry_snapshot"]
    mas_status = st.session_state["registry_mas_status"]

    with top_l:
        if is_hosted_cloud_mode() and not snap.mlflow_reachable:
            st.info(
                "**Hosted Cloud Security Boundary:** Your local MLflow tracking server "
                f"(`{MLFLOW_TRACKING_URI}`) and local SAS `.astore` binary are intentionally kept "
                "private on your workstation and are **not exposed to the public internet**. "
                "Run the local application to inspect live MLflow versions (`v1 @champion`, `v2` "
                "governance demo) and local SHA-256 verification."
            )
        elif snap.mlflow_reachable and not snap.error_message:
            st.success(
                f"Connected dynamically to MLflow at `{snap.tracking_uri}` "
                f"(Last refreshed: {snap.fetched_at_utc})."
            )
        else:
            st.warning(snap.error_message or f"MLflow unreachable at `{MLFLOW_TRACKING_URI}`.")

    # Spacious 2 x 2 KPI grid so long model names never clip or overflow
    champ = snap.champion_version
    champ_ver_label = f"v{champ.version}" if champ else "Unavailable"
    champ_sas_ver = champ.tags.get("sas_version", "N/A") if champ else "N/A"
    integrity_label = (
        snap.artifact_integrity.status if snap.artifact_integrity else "Unknown"
    )

    r1 = st.columns(2, gap="medium")
    with r1[0]:
        render_kpi_card(
            "Registered MLflow Model",
            snap.registered_model_name,
            f"Tracking URI: {snap.tracking_uri}",
            wrap_value=True,
        )
    with r1[1]:
        render_kpi_card(
            f"Dynamic @{snap.champion_alias} Alias",
            champ_ver_label,
            f"SAS version tag: v{champ_sas_ver}" if champ else "MLflow offline / alias unset",
        )

    r2 = st.columns(2, gap="medium")
    with r2[0]:
        render_kpi_card(
            "Total Registered Versions",
            str(len(snap.all_versions)) if snap.mlflow_reachable else "—",
            "Retrieved dynamically from MLflow (never hardcoded)",
        )
    with r2[1]:
        render_kpi_card(
            "Local ASTORE Integrity",
            integrity_label,
            f"Expected {EXPECTED_ASTORE_SIZE:,} bytes | SHA-256 verified",
        )

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    # Three Independent Versioning Systems Table
    st.subheader("1. Independent Model Versioning Systems")
    st.info(
        "**Model Governance Rule:** SAS Model Manager, MLflow Model Registry, and SAS MAS "
        "are **independent versioning systems**. Promoting or rolling back the MLflow "
        "`@champion` alias does **not** automatically change the live SAS MAS scoring endpoint."
    )

    mas_live_ver = (
        f"v{mas_status.mas_version}.{mas_status.mas_revision}"
        if (mas_status.connected and mas_status.authenticated and mas_status.mas_version is not None)
        else f"v{SAS_MAS_VERSION_DISPLAY} (auth pending for live probe)"
    )
    gov_df = pd.DataFrame(
        [
            {
                "System": "SAS Model Manager",
                "Identifier": "Gradient Boosting (Pipeline 1)",
                "Active Version": f"v{SAS_MODEL_VERSION}",
                "Role": "Authoritative SAS Viya training & monitoring champion",
            },
            {
                "System": "MLflow Model Registry",
                "Identifier": snap.registered_model_name,
                "Active Version": f"{champ_ver_label} (@{snap.champion_alias})",
                "Role": "Experiment tracking, ASTORE provenance & alias governance",
            },
            {
                "System": "SAS Micro Analytic Service (MAS)",
                "Identifier": f"{mas_status.module_name or SAS_MAS_MODULE_NAME} ({mas_status.module_id or SAS_MAS_MODULE_ID})",
                "Active Version": mas_live_ver,
                "Role": "Live REST scoring runtime serving real predictions",
            },
        ]
    )
    st.dataframe(gov_df, use_container_width=True, hide_index=True)

    st.markdown("---")

    # Local Artifact Integrity Verification
    st.subheader("2. SAS ASTORE Artifact Integrity Verification")
    art = snap.artifact_integrity
    if art is not None:
        if art.passed:
            st.success(f"**{art.status}:** {art.details}")
        else:
            st.error(f"**{art.status}:** {art.details}")

        art_rows = [
            {"Property": "Artifact Path", "Value": str(ASTORE_PATH)},
            {
                "Property": "Runtime Requirement",
                "Value": "SAS ASTORE binary (requires SAS scoring runtime; not a Python/pyfunc model)",
            },
            {"Property": "Expected Byte Size", "Value": f"{EXPECTED_ASTORE_SIZE:,} bytes"},
            {
                "Property": "Actual Local Byte Size",
                "Value": (
                    f"{art.metadata['actual_size']:,} bytes"
                    if "actual_size" in art.metadata
                    else "File missing"
                ),
            },
            {"Property": "Expected SHA-256", "Value": EXPECTED_ASTORE_SHA256},
            {
                "Property": "Computed Local SHA-256",
                "Value": art.metadata.get("actual_sha256", "N/A"),
            },
        ]
        if snap.sha256_matches_registry_tag is not None:
            art_rows.append(
                {
                    "Property": "Matches MLflow @champion Tag SHA-256",
                    "Value": (
                        "YES — Verified"
                        if snap.sha256_matches_registry_tag
                        else "NO — Mismatch Detected"
                    ),
                }
            )
        st.dataframe(pd.DataFrame(art_rows), use_container_width=True, hide_index=True)

    st.markdown("---")

    # Side-by-side Registry Champion vs Live MAS Module
    st.subheader("3. Registry Champion Metadata vs Deployed SAS MAS Endpoint")
    sep1, sep2 = st.columns(2, gap="large")
    with sep1:
        st.markdown("#### MLflow Registered Champion")
        if champ:
            st.markdown(
                f"""
                <div class="rs-card">
                    <p><strong>Model Name:</strong> <code>{snap.registered_model_name}</code></p>
                    <p><strong>MLflow Version:</strong> <code>v{champ.version}</code> (Alias: <code>@{snap.champion_alias}</code>)</p>
                    <p><strong>Run ID:</strong> <code>{champ.run_id}</code></p>
                    <p><strong>Experiment:</strong> <code>{champ.experiment_name or champ.experiment_id or 'N/A'}</code></p>
                    <p><strong>Created (UTC):</strong> {champ.creation_timestamp_utc}</p>
                    <p><strong>Artifact URI:</strong> <code>{champ.source}</code></p>
                    <p><strong>Description:</strong> {champ.description or '—'}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.warning("MLflow champion version details unavailable while tracking server is offline.")

    with sep2:
        st.markdown("#### Independently Verified SAS MAS Deployment")
        badge = (
            '<span class="rs-badge rs-badge-low">VERIFIED LIVE</span>'
            if (mas_status.connected and mas_status.authenticated)
            else '<span class="rs-badge rs-badge-warn">AUTH / CONNECTION PENDING</span>'
        )
        st.markdown(
            f"""
            <div class="rs-card">
                <p>{badge}</p>
                <p><strong>Published Module:</strong> <code>{mas_status.module_name or SAS_MAS_MODULE_NAME}</code></p>
                <p><strong>Module ID:</strong> <code>{mas_status.module_id or SAS_MAS_MODULE_ID}</code></p>
                <p><strong>MAS Version / Revision:</strong> <code>{mas_live_ver}</code></p>
                <p><strong>SAS Source URI:</strong> <code>{mas_status.source_uri or 'Requires authenticated MAS check'}</code></p>
                <p><strong>Status:</strong> {mas_status.message}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if snap.mlflow_reachable and snap.all_versions:
        st.markdown("---")
        st.subheader("4. All Registered Model Versions (Live from MLflow)")

        ver_rows = [
            {
                "Version": f"v{v.version}",
                "Aliases": ", ".join(f"@{a}" for a in v.aliases) or "—",
                "Status": v.status,
                "Created (UTC)": v.creation_timestamp_utc,
                "Experiment": v.experiment_name or v.experiment_id or "—",
                "Run ID": v.run_id,
                "SAS Version Tag": v.tags.get("sas_version", "—"),
                "Validation AUC": v.run_metrics.get("validation_auc"),
                "Validation KS": v.run_metrics.get("validation_ks"),
            }
            for v in snap.all_versions
        ]
        st.dataframe(pd.DataFrame(ver_rows), use_container_width=True, hide_index=True)

        if champ:
            t_col, m_col = st.columns(2, gap="large")
            with t_col:
                st.markdown(f"#### Champion (v{champ.version}) Version Tags")
                if champ.tags:
                    st.dataframe(
                        pd.DataFrame(
                            [{"Tag": k, "Value": v} for k, v in sorted(champ.tags.items())]
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.caption("No version tags recorded.")

            with m_col:
                st.markdown(f"#### Champion (v{champ.version}) Run Performance Metrics")
                if champ.run_metrics:
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {"Metric": k, "Value": round(v, 6)}
                                for k, v in sorted(champ.run_metrics.items())
                            ]
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.caption("No run metrics recorded.")
