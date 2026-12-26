"""
Document builders and cloud-queue writers for OCR data, final output, and
debugging information.

Documents are enqueued as JSON and POSTed to baseline-cad-api
(``POST /api/sync/{collection}/batch``). There is no local MongoDB.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import traceback
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

try:
    import bson
except ImportError:
    bson = None

from cloud_sync.config import CloudSyncConfig
from cloud_sync.queue import enqueue_for_sync
from cloud_sync.sync_runner import run_sync

# Set by the EDDE server for a batch a wizard user submitted: "wiz-<Echo user id>"
# (edde_server.attribution.ENV_SOURCE_USER_ID). Every queued document gets it as source_user_id;
# source_node_id stays the machine that processed it.
SOURCE_USER_ENV = "EDDE_SOURCE_USER_ID"


class MongoDBManager:
    """Builds EDDE documents and writes them to the cloud-sync file queue.

    The class name is kept so Engineering-Drawing-Data-Extraction.py call
    sites stay unchanged. Nothing here opens a MongoClient.
    """

    def __init__(
        self,
        cfg: CloudSyncConfig,
        errors_collection_name: str = "processing_errors",
    ):
        self.cfg = cfg
        self.errors_collection_name = errors_collection_name

    def is_connected(self) -> bool:
        return self.cfg.enabled

    def close(self) -> None:
        if not self.cfg.enabled:
            return
        result = run_sync(self.cfg)
        if result.had_errors or any(
            item.status == "busy" for item in result.per_collection
        ):
            logging.warning("Cloud sync completion drain left documents queued")
        else:
            logging.info("Cloud sync completion drain finished")

    def _generate_document_id(self, image_path: str, timestamp: datetime) -> str:
        hash_input = f"{image_path}_{timestamp.isoformat()}"
        return hashlib.md5(hash_input.encode()).hexdigest()

    @staticmethod
    def _new_string_id() -> str:
        return uuid.uuid4().hex

    @staticmethod
    def _to_bson_safe(value):
        """Recursively convert numpy/pandas scalar types to native Python types.

        pandas ``DataFrame.to_dict`` and ``Series.sum()``/``.nunique()`` yield
        numpy scalars (``np.int64``, ``np.float64``) that are not JSON-safe.
        Containers are walked recursively; ``NaN``/``NaT`` become ``None``;
        ``datetime`` is left as-is (serialized to ISO when enqueued).
        """
        if isinstance(value, dict):
            return {str(k): MongoDBManager._to_bson_safe(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [MongoDBManager._to_bson_safe(v) for v in value]
        if isinstance(value, np.ndarray):
            return [MongoDBManager._to_bson_safe(v) for v in value.tolist()]
        if value is pd.NaT:
            return None
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            f = float(value)
            return None if math.isnan(f) else f
        if isinstance(value, np.bool_):
            return bool(value)
        if isinstance(value, np.datetime64):
            ts = pd.Timestamp(value)
            return None if pd.isna(ts) else ts.to_pydatetime()
        if isinstance(value, pd.Timestamp):
            return None if pd.isna(value) else value.to_pydatetime()
        if isinstance(value, float) and math.isnan(value):
            return None
        return value

    def _persist(self, collection_name: str, document: dict) -> Optional[str]:
        if not self.is_connected():
            return None
        user = os.environ.get(SOURCE_USER_ENV, "").strip()
        if user:
            document = {**document, "source_user_id": user}
        try:
            return enqueue_for_sync(self.cfg, collection_name, document)
        except Exception as exc:
            logging.warning("Failed to enqueue %s document: %s", collection_name, exc)
            return None

    def insert_ocr_data(
        self,
        collection_name: str,
        bounding_box_df: pd.DataFrame,
        image_path: str,
        metadata: Optional[Dict] = None,
        processing_stage: str = "ocr_extraction",
    ):
        if not self.is_connected():
            logging.warning("Cloud sync disabled, skipping OCR data insertion")
            return None

        try:
            timestamp = datetime.utcnow()
            doc_id = self._generate_document_id(image_path, timestamp)
            records = bounding_box_df.to_dict("records")
            document = {
                "_id": doc_id,
                "document_id": doc_id,
                "image_path": image_path,
                "processing_timestamp": timestamp,
                "processing_stage": processing_stage,
                "total_records": len(records),
                "ocr_data": records,
                "data_schema": {
                    "columns": (
                        list(bounding_box_df.columns) if not bounding_box_df.empty else []
                    ),
                    "dtypes": (
                        {col: str(bounding_box_df[col].dtype) for col in bounding_box_df.columns}
                        if not bounding_box_df.empty
                        else {}
                    ),
                },
                "metadata": metadata or {},
                "debug_info": {
                    "dataframe_shape": (
                        bounding_box_df.shape if not bounding_box_df.empty else (0, 0)
                    ),
                    "has_data": not bounding_box_df.empty,
                    "null_counts": (
                        bounding_box_df.isnull().sum().to_dict()
                        if not bounding_box_df.empty
                        else {}
                    ),
                },
            }
            document = self._to_bson_safe(document)
            persisted_id = self._persist(collection_name, document)
            if persisted_id:
                logging.info("Queued OCR data for %s with ID: %s", image_path, persisted_id)
            return persisted_id
        except Exception as e:
            logging.warning(f"Failed to store OCR data for {image_path}: {e}")
            self.store_error("ocr_insertion", image_path, str(e), traceback.format_exc())
            return None

    def insert_final_output(
        self,
        collection_name: str,
        final_df: pd.DataFrame,
        image_path: str,
        metadata: Optional[Dict] = None,
        processing_stage: str = "final_processing",
        related_ocr_id: Optional[str] = None,
    ):
        if not self.is_connected():
            logging.warning("Cloud sync disabled, skipping final output insertion")
            return None

        try:
            timestamp = datetime.utcnow()
            doc_id = self._generate_document_id(image_path, timestamp)
            records = final_df.to_dict("records")
            document = {
                "_id": doc_id,
                "document_id": doc_id,
                "image_path": image_path,
                "processing_timestamp": timestamp,
                "processing_stage": processing_stage,
                "total_records": len(records),
                "final_data": records,
                "related_ocr_id": related_ocr_id,
                "data_schema": {
                    "columns": list(final_df.columns) if not final_df.empty else [],
                    "dtypes": (
                        {col: str(final_df[col].dtype) for col in final_df.columns}
                        if not final_df.empty
                        else {}
                    ),
                },
                "metadata": metadata or {},
                "debug_info": {
                    "dataframe_shape": final_df.shape if not final_df.empty else (0, 0),
                    "has_data": not final_df.empty,
                    "null_counts": (
                        final_df.isnull().sum().to_dict() if not final_df.empty else {}
                    ),
                    "sample_values": (
                        final_df.head(3).to_dict("records") if not final_df.empty else []
                    ),
                },
            }
            document = self._to_bson_safe(document)
            persisted_id = self._persist(collection_name, document)
            if persisted_id:
                logging.info("Queued final output for %s with ID: %s", image_path, persisted_id)
            return persisted_id
        except Exception as e:
            logging.error(f"Error inserting final output for {image_path}: {e}")
            logging.error(traceback.format_exc())
            self.store_error(
                "final_output_insertion", image_path, str(e), traceback.format_exc()
            )
            raise

    def insert_processing_pipeline_state(
        self,
        collection_name: str,
        image_path: str,
        stage: str,
        input_data: Optional[Dict] = None,
        output_data: Optional[Dict] = None,
        run_id: Optional[str] = None,
        execution_time: Optional[float] = None,
        status: str = "success",
        error_info: Optional[Dict] = None,
    ):
        if not self.is_connected():
            return None

        try:
            timestamp = datetime.utcnow()
            doc_id = self._new_string_id()
            document = {
                "_id": doc_id,
                "image_path": image_path,
                "image_name": os.path.basename(str(image_path)) if image_path else "",
                "run_id": run_id,
                "timestamp": timestamp,
                "stage": stage,
                "status": status,
                "input_data": input_data or {},
                "output_data": output_data or {},
                "execution_time_seconds": execution_time,
                "error_info": error_info or {},
            }
            document = self._to_bson_safe(document)
            persisted_id = self._persist(collection_name, document)
            logging.debug("Queued pipeline state for %s at stage %s", image_path, stage)
            return persisted_id
        except Exception as e:
            logging.warning(
                "Failed to store pipeline state for %s at stage %s: %s",
                image_path,
                stage,
                e,
            )
            return None

    def insert_batch_final_output(
        self,
        collection_name: str,
        final_df: pd.DataFrame,
        directory_path: str,
        metadata: Optional[Dict] = None,
        processing_stage: str = "batch_processing",
        max_bson_bytes: int = 12 * 1024 * 1024,
    ):
        if not self.is_connected():
            logging.warning("Cloud sync disabled, skipping batch final output insertion")
            return None

        try:
            timestamp = datetime.utcnow()
            doc_id = self._generate_document_id(directory_path, timestamp)
            records = final_df.to_dict("records")
            document = {
                "_id": doc_id,
                "document_id": doc_id,
                "directory_path": directory_path,
                "processing_timestamp": timestamp,
                "processing_stage": processing_stage,
                "total_records": len(records),
                "final_data": records,
                "data_schema": {
                    "columns": list(final_df.columns) if not final_df.empty else [],
                    "dtypes": (
                        {col: str(final_df[col].dtype) for col in final_df.columns}
                        if not final_df.empty
                        else {}
                    ),
                },
                "metadata": metadata or {},
                "debug_info": {
                    "dataframe_shape": final_df.shape if not final_df.empty else (0, 0),
                    "has_data": not final_df.empty,
                    "null_counts": (
                        final_df.isnull().sum().to_dict() if not final_df.empty else {}
                    ),
                    "column_statistics": (
                        self._calculate_column_statistics(final_df)
                        if not final_df.empty
                        else {}
                    ),
                },
            }
            document = self._to_bson_safe(document)

            if bson is not None and max_bson_bytes:
                doc_size = len(bson.encode(document))
                if doc_size > max_bson_bytes:
                    logging.warning(
                        "Batch final output for %s is %d bytes (> %d); "
                        "storing summary without final_data rows",
                        directory_path,
                        doc_size,
                        max_bson_bytes,
                    )
                    document["final_data"] = []
                    document["final_data_omitted"] = True
                    document["final_data_omitted_reason"] = (
                        f"{doc_size} bytes exceeds max_bson_bytes={max_bson_bytes}"
                    )

            persisted_id = self._persist(collection_name, document)
            if persisted_id:
                logging.info(
                    "Queued batch final output for %s with ID: %s",
                    directory_path,
                    persisted_id,
                )
            return persisted_id
        except Exception as e:
            logging.warning(
                f"Failed to store batch final output for {directory_path}: {e}"
            )
            self.store_error(
                "batch_insertion", directory_path, str(e), traceback.format_exc()
            )
            return None

    def _calculate_column_statistics(self, df: pd.DataFrame) -> Dict:
        stats = {}
        for col in df.columns:
            col_data = df[col]
            stats[col] = {
                "dtype": str(col_data.dtype),
                "null_count": col_data.isnull().sum(),
                "unique_count": col_data.nunique(),
                "sample_values": (
                    col_data.dropna().head(5).tolist() if not col_data.empty else []
                ),
            }
        return stats

    def store_error(
        self,
        error_type: str,
        context: str,
        error_message: str,
        traceback_str: str,
        additional_data: Optional[Dict] = None,
    ):
        if not self.is_connected():
            return

        try:
            error_doc = {
                "_id": self._new_string_id(),
                "error_type": error_type,
                "context": context,
                "error_message": error_message,
                "traceback": traceback_str,
                "timestamp": datetime.utcnow(),
                "additional_data": additional_data or {},
            }
            self._persist(self.errors_collection_name, self._to_bson_safe(error_doc))
            logging.debug(f"Stored error: {error_type} for {context}")
        except Exception as e:
            logging.error(f"Failed to store error in cloud queue: {e}")

    _store_error = store_error

    def insert_processing_log(self, collection_name: str, log_data: Dict):
        if not self.is_connected():
            logging.warning("Cloud sync disabled, skipping processing log insertion")
            return None

        try:
            if "timestamp" not in log_data:
                log_data = {**log_data, "timestamp": datetime.utcnow()}
            enhanced_log = {
                "_id": self._new_string_id(),
                "timestamp": log_data.get("timestamp", datetime.utcnow()),
                "log_level": log_data.get("log_level", "INFO"),
                "message": log_data.get("message", ""),
                "context": log_data.get("context", {}),
                "metadata": log_data.get("metadata", {}),
                "raw_log_data": log_data,
            }
            return self._persist(collection_name, self._to_bson_safe(enhanced_log))
        except Exception as e:
            logging.error(f"Error inserting processing log: {e}")
            return None

    def store_configuration_snapshot(self, collection_name: str, config_dict: Dict):
        if not self.is_connected():
            return None

        try:
            timestamp = datetime.utcnow()
            doc_id = self._new_string_id()
            document = {
                "_id": doc_id,
                "timestamp": timestamp,
                "configuration": config_dict,
                "version": config_dict.get("version", "unknown"),
            }
            persisted_id = self._persist(collection_name, self._to_bson_safe(document))
            if persisted_id:
                logging.info("Queued configuration snapshot with ID: %s", persisted_id)
            return persisted_id or doc_id
        except Exception as e:
            logging.error(f"Error storing configuration snapshot: {e}")
            return None

    def create_indexes(self, collection_name: str, indexes: List[Any]):
        """No-op. Cloud indexes are owned by the processing cluster, not EDDE."""
        return

    def query_by_image_path(
        self,
        collection_name: str,
        image_path: str,
        sort_field: str = "processing_timestamp",
    ) -> List[Dict]:
        """Local lookup is no longer available; documents live in cloud MongoDB."""
        return []
