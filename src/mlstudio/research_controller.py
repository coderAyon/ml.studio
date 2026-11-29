"""Qt coordination for research experiments; CPU work stays off the UI thread."""
from dataclasses import asdict
import copy
import hashlib
import json
from pathlib import Path
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QFileDialog
from .holdout import ResearchConfig, research_options
from .safety import safety_advice
from .training import REGRESSION
from .jobs import JobCancelled


class ResearchCoordinator(QObject):
    progress=Signal(str)

    def __init__(self,bridge):
        super().__init__(bridge)
        self.bridge=bridge
        self.session=None
        self.key=None
        self.cached=None
        self.prior_exposures=0
        self._safety_key=None
        self._safety=[]
        self.progress.connect(bridge.on_status)

    @property
    def options(self):
        return self.bridge.controller.validation_options or research_options()

    def config(self):
        controller=self.bridge.controller
        return ResearchConfig(target=controller.target.currentText(),task="regression" if controller.algorithm.currentText() in REGRESSION else "classification",preparation=self.bridge.training_preparation(),**self.options)

    def holdout_design(self):
        options = self.options
        protocol = options['protocol']
        column = {'group':options['group'], 'time':options['time_column']}.get(protocol, '')
        return {'protocol':protocol, 'column':column}

    def signature(self):
        controller=self.bridge.controller
        return (controller.dataset.revision_id if controller.dataset else None,json.dumps(asdict(self.config()),sort_keys=True))

    def invalidate_if_changed(self):
        if self.key is not None and self.key!=self.signature():
            self.session,self.cached,self.key=None,None,None

    def state(self):
        self.invalidate_if_changed()
        controller=self.bridge.controller
        cfg=self.config()
        sig=self.signature()
        ready=bool(controller.dataset and self._safety_key==sig)
        safety=self._safety if ready else []
        return {"options":self.options,"config":asdict(cfg),"safety":safety,"safety_ready":ready,"session":self.cached,"prior_final_exposures":self.prior_exposures,"final_locked":bool(self.session and self.session.final_used),"data_in_pack":"Research ZIP contains the active dataset and original-source path. It is saved locally; no data is uploaded."}

    def command(self,action,data):
        controller=self.bridge.controller
        self.invalidate_if_changed()
        if action=="research_safety_refresh":
            if controller.dataset is None:raise ValueError("Import a dataset before reviewing validation safety.")
            frame=controller.dataset.current_view;cfg=self.config();sig=self.signature()
            if self._safety_key==sig:return
            def complete(result):
                if self.signature()==sig:self._safety=result;self._safety_key=sig
            self._background(lambda:safety_advice(frame,cfg),
                             "Validation safety review completed.",complete)
            return
        if action=="research_config":
            if self.session and self.session.final_used and not data.get("acknowledge_reset"):
                raise ValueError("Final outcomes were inspected. Resetting cannot make the same data independent; explicitly acknowledge a new exploratory study.")
            proposed={key:data.get(key,value) for key,value in self.options.items()}
            controller.validation_options=research_options(proposed)
            self.session,self.cached,self.key=None,None,None
            self.bridge.training_preview = self.bridge.training_comparison = None
            self.bridge.announce("Research design saved. Previous results cleared; no data was changed.")
            return
        if action=="research_export":
            if self.session is None:raise ValueError("Run a research experiment before exporting a research pack.")
            path,_=QFileDialog.getSaveFileName(self.bridge.parent(),"Export research pack (includes active dataset)","MLStudio-Research.zip","ZIP (*.zip)")
            if not path:return
            controller.protect_output(path)
            source=Path(controller.source)
            if Path(path).resolve()==source.resolve():raise ValueError("Choose a new output path.")
            provenance={"source":str(source),"source_sha256":hashlib.sha256(source.read_bytes()).hexdigest() if source.is_file() else None,"active_version":controller.dataset.index,"transformations":controller.dataset.log[:controller.dataset.index],"prior_final_exposures":self.prior_exposures,"offline":True}
            session=self.session
            def write_pack():
                from .research_export import export_pack
                return export_pack(path,session,provenance)
            self._background(write_pack,"Research pack exported locally, including active data and runnable Python.",persist=False)
            return
        if action not in {"research_compare","research_impact","research_final"}:raise ValueError("Unknown research command.")
        frame=controller.require_data()
        budget=controller.settings.value("researchRowBudget",20000,type=int)
        if len(frame)>budget:
            raise ValueError(f"Dataset exceeds the configured research budget of {budget:,} rows. Adjust it in Settings or use a smaller extract.")
        from .preparation_options import assert_evaluation_ready
        assert_evaluation_ready(controller.dataset)
        cfg=self.config();sig=self.signature()
        if not cfg.target:raise ValueError("Select the outcome column in Safety Advisor first.")
        algorithms=data.get("algorithms",[])
        algorithm=data.get("algorithm",controller.algorithm.currentText())
        variant=data.get("variant","baseline")
        if self.session is None:
            # Source-row content fingerprint also audits target/protocol changes across sessions.
            source=Path(controller.source)
            fingerprint=hashlib.sha256(source.read_bytes() if source.is_file() else frame.to_json(orient="split",date_format="iso").encode()).hexdigest()
        else:fingerprint=self.fingerprint
        exposure_hash=None
        if action=="research_final":
            if not data.get("confirmed"):raise ValueError("Confirm your candidate before unlocking the reserved final test.")
            if self.session is None or (self.session.comparison is None and self.session.impact_result is None):raise ValueError("Run development CV or an impact experiment before final evaluation.")
            scored=bool(self.session.comparison and self.session.comparison.get('scored_folds')) or bool(self.session.impact_result and any(row.get('scored_folds') for row in self.session.impact_result.get('variants',[])))
            if not scored:raise ValueError('The development design produced no valid comparison score. Review class coverage or choose a validation design that can evaluate every class before using the reserved final test.')
            if self.session.final_used:raise ValueError("Final test already inspected. Error Detective shows that one evaluation.")
            if self.prior_exposures and not data.get("acknowledge_exposure"):raise ValueError("This dataset has previous final-test exposure. Acknowledge that this result is exploratory, or use new external data.")
            exposure_hash=hashlib.sha256(json.dumps(self.session.test_positions).encode()).hexdigest()
        def work():
            from .research import ResearchSession
            # A cancelled/failed worker must not mutate the published research
            # session (final_used is deliberately one-shot after a real result).
            session=copy.deepcopy(self.session) if self.session is not None else ResearchSession(frame,cfg)
            if action=="research_compare":session.compare(algorithms,self.progress.emit)
            elif action=="research_impact":session.impact(algorithm,self.progress.emit)
            else:session.evaluate_final(algorithm,variant)
            return session
        def complete(session):
            if self.signature()!=sig:return
            if action=="research_final":controller.store.record_final_exposure(fingerprint,exposure_hash)
            self.session=session;self.key=sig;self.fingerprint=fingerprint
            self.cached=session.snapshot()
            self.prior_exposures=controller.store.final_exposure_count(fingerprint)
            payload={"metadata":{"target":cfg.target,"protocol":cfg.protocol,"features":session.features,"research_config":asdict(cfg)},"metrics":session.final_result["metrics"] if session.final_result else {},"research":self.cached}
            controller.store.add({"research_compare":"Reliability CV","research_impact":"Preprocessing Impact","research_final":"Final Evaluation"}[action],payload)
            controller.refresh_history()
            self.bridge.publish()
        self._background(work,"Research experiment completed. Results are stored locally.",complete)

    def _background(self,function,message,complete=None,persist=True):
        # Convert worker errors to the embedded notification, keeping hidden native
        # controller message boxes from trapping the modern interface.
        def guarded():
            try:return {"value":function()}
            except JobCancelled:raise
            except Exception as exc:return {"error":str(exc)}
        def done(result):
            if "error" in result:
                if self.session:self.cached=self.session.snapshot()
                self.bridge.announce(result["error"],"error")
            else:
                if complete:complete(result["value"])
                self.bridge.announce(message)
            self.bridge.publish()
        self.bridge.controller.background(guarded,done,"Running local research experiment…")
