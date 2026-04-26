import logging
from typing import Any, Dict, Optional

from src.utils.database import AgentRun, get_db_session

logger = logging.getLogger(__name__)


class AgentRunStore:
    """Persists coarse agent-run audit data without coupling it to graph logic."""

    def start(
        self,
        run_id: str,
        session_id: Optional[str],
        request: Dict[str, Any],
        route: Optional[str] = None,
    ) -> None:
        db = get_db_session()
        try:
            run = AgentRun(
                run_id=run_id,
                session_id=session_id,
                route=route,
                status="started",
                request=request,
            )
            db.add(run)
            db.commit()
        except Exception as exc:
            db.rollback()
            logger.warning("Could not persist agent run start: %s", exc)
        finally:
            db.close()

    def finish(
        self,
        run_id: str,
        route: str,
        status: str,
        timings: Optional[Dict[str, Any]] = None,
        trace_summary: Optional[Any] = None,
        response: Optional[Dict[str, Any]] = None,
        planner_output: Optional[Dict[str, Any]] = None,
        evidence_grades: Optional[Dict[str, Any]] = None,
        retry_count: int = 0,
        error: Optional[str] = None,
    ) -> None:
        db = get_db_session()
        try:
            run = db.query(AgentRun).filter(AgentRun.run_id == run_id).first()
            if not run:
                run = AgentRun(run_id=run_id, status=status)
                db.add(run)

            run.route = route
            run.status = status
            run.timings = timings or {}
            run.trace_summary = trace_summary or []
            run.response = response or {}
            run.planner_output = planner_output or {}
            run.evidence_grades = evidence_grades or {}
            run.retry_count = retry_count
            run.error = error
            db.commit()
        except Exception as exc:
            db.rollback()
            logger.warning("Could not persist agent run finish: %s", exc)
        finally:
            db.close()
