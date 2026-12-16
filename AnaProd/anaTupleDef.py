import AnaProd.baseline as AnaBaseline
import FLAF.Common.BaselineSelection as CommonBaseline
import FLAF.Common.KinematicVariations as KinematicVariations
from FLAF.Common.AnaTupleSelection import (
    active_trigger_paths,
    define_active_trigger_or,
    selection_cuts,
)
from FLAF.Common.Setup import anaTupleParam

loadTF = False
loadHHBtag = False
lepton_legs = ["lep1", "lep2"]
offline_legs = ["lep1", "lep2"]


MuonObservables = [
    "mediumId",
    "tightId",
    "highPtId",
    "pfIsoId",
    "mediumPromptId",
    "looseId",
    "miniIsoId",
    "mvaMuID_WP",
    "tkRelIso",
    "pfRelIso04_all",
    "pfRelIso03_all",
    "miniPFRelIso_all",
]
ElectronObservables = [
    "mvaNoIso_WP80",
    "mvaIso_WP80",
    "mvaNoIso_WP90",
    "mvaIso_WP90",
    "pfRelIso03_all",
    "mvaIso",
    "mvaNoIso",
    "miniPFRelIso_all",
    # Dropped from the Electron_sel baseline, kept here so the gap veto and the
    # impact-parameter cuts can be re-applied downstream.
    "dxy",
    "dz",
    "sip3d",
    "superclusterEta",
]

TauObservables = [
    "idDeepTau2018v2p5VSe",
    "idDeepTau2018v2p5VSjet",
    "idDeepTau2018v2p5VSmu",
    "decayMode",
]

EMuObservables = [
    (ElectronObservables, "e", "Electron"),
    (MuonObservables, "mu", "Muon"),
]

EMuTauObservables = EMuObservables + [(TauObservables, "tau", "Tau")]

JetObservables = [
    "PNetRegPtRawCorr",
    "PNetRegPtRawCorrNeutrino",
    "PNetRegPtRawRes",
    "rawFactor",
    "btagPNetB",
    "btagUParTAK4B",
    "btagPNetCvB",
    "btagPNetCvL",
    # "btagPNetCvNotB",
    "btagPNetQvG",
    "btagPNetTauVJet",
    "chEmEF",
    "chHEF",
    # "chMultiplicity",
    # "hfEmEF",
    # "hfHEF",
    "hfadjacentEtaStripsSize",
    "hfcentralEtaStripSize",
    "hfsigmaEtaEta",
    "hfsigmaPhiPhi",
    "jetId",
    "muEF",
    "muonSubtrFactor",
    "nConstituents",
    "nElectrons",
    "nMuons",
    "nSVs",
    "neEmEF",
    "neHEF",
    # "neMultiplicity",
    "ptRes",
    "idbtagPNetB",
    "idbtagUParTAK4B",
    "area",
]  # 2024

JetObservablesMC = ["hadronFlavour", "partonFlavour"]

FatJetObservables = [
    "area",
    # "chEmEF",
    # "chHEF",
    # "chMultiplicity",
    # "globalParT2_QCD0HF",
    # "globalParT2_QCD1HF",
    # "globalParT2_QCD2HF",
    # "globalParT2_TopW",
    # "globalParT2_TopbW",
    # "globalParT2_TopbWev",
    # "globalParT2_TopbWmv",
    # "globalParT2_TopbWq",
    # "globalParT2_TopbWqq",
    # "globalParT2_TopbWtauhv",
    # "globalParT2_Xbb",
    # "globalParT2_XbbVsQCD",
    # "globalParT2_Xcc",
    # "globalParT2_Xcs",
    # "globalParT2_Xgg",
    # "globalParT2_Xqq",
    # "globalParT2_Xtauhtaue",
    # "globalParT2_Xtauhtauh",
    # "globalParT2_Xtauhtaum",
    # "globalParT_massRes",
    # "globalParT_massVis",
    "jetId",
    "lsf3",
    # The soft-drop mass is stored as SelectedFatJet_softDropMass (defineFatJetVariables), not the NanoAOD msoftdrop.
    # "muEF",
    "n2b1",
    "n3b1",
    "nConstituents",
    # "neEmEF",
    # "neHEF",
    # "neMultiplicity",
    # "particleNetLegacy_QCD",
    # "particleNetLegacy_QCDb",
    # "particleNetLegacy_QCDbb",
    # "particleNetLegacy_QCDc",
    # "particleNetLegacy_QCDcc",
    # "particleNetLegacy_QCDothers",
    # "particleNetLegacy_Xbb",
    # "particleNetLegacy_Xcc",
    # "particleNetLegacy_Xqq",
    # "particleNetLegacy_mass",
    "particleNetWithMass_H4qvsQCD",
    "particleNetWithMass_HbbvsQCD",
    "particleNetWithMass_HccvsQCD",
    "particleNetWithMass_QCD",
    "particleNetWithMass_TvsQCD",
    "particleNetWithMass_WvsQCD",
    "particleNetWithMass_ZvsQCD",
    "particleNet_QCD",
    "particleNet_QCD0HF",
    "particleNet_QCD1HF",
    "particleNet_QCD2HF",
    # "particleNet_Xbb",
    "particleNet_XbbVsQCD",
    "particleNet_XccVsQCD",
    "particleNet_XggVsQCD",
    "particleNet_XqqVsQCD",
    "particleNet_XteVsQCD",
    "particleNet_XtmVsQCD",
    "particleNet_XttVsQCD",
    "particleNet_massCorr",
    "rawFactor",
    "tau1",
    "tau2",
    "tau3",
    "tau4",
]

FatJetObservablesMC = ["hadronFlavour"]

SubJetObservables = ["btagDeepB", "eta", "mass", "phi", "pt", "rawFactor"]
SubJetObservablesMC = ["hadronFlavour", "nBHadrons", "nCHadrons"]

defaultColToSave = [
    "FullEventId",
    "luminosityBlock",
    "run",
    "event",
    "period",
    "X_mass",
    "X_spin",
    "isData",
    # "PuppiMET_covXX",
    # "PuppiMET_covXY",
    # "PuppiMET_covYY",
    # "PuppiMET_significance",
    "PuppiMET_sumEt",
    "PV_npvs",
    "SoftActivityJetHT",
    "SoftActivityJetHT2",
    "SoftActivityJetHT5",
    "SoftActivityJetHT10",
    "SoftActivityJetNjets2",
    "SoftActivityJetNjets5",
    "SoftActivityJetNjets10",
]

# Add this functionality eventually
MCObservables = [
    # The LHE weight vectors are not copied: pdf and qcd_scale read them straight from
    # NanoAOD at AnaTuple and persist weight_pdf_* / weight_qcd_scale_* instead, and
    # parton_shower does the same with PSWeight. Nothing reads the renamed copies.
    "nLHEPart",
    "LHEPart_eta",
    "LHEPart_incomingpz",
    "LHEPart_mass",
    "LHEPart_pdgId",
    "LHEPart_phi",
    "LHEPart_pt",
    "LHEPart_spin",
    "LHEPart_status",
    "LHE_AlphaS",
    "LHE_HT",
    "LHE_HTIncoming",
    "LHE_Nb",
    "LHE_Nc",
    "LHE_Nglu",
    "LHE_Njets",
    "LHE_NpLO",
    "LHE_NpNLO",
    "LHE_Nuds",
    "LHE_Vpt",
]

PtEtaPhiM = ["pt", "eta", "phi", "mass"]

# Generator collections the anaTuple keeps whole (every branch of the input): all generator
# matching is made downstream (FLAF DefineGenObjects, the leg match in defineLeptonVariables).
StoredGenCollections = ["GenPart", "GenJet", "GenJetAK8", "SubGenJetAK8"]

# NanoAOD branches the anaTuple keeps, by collection: every branch the analysis reads downstream
# (Analysis/, AnaProd/baseline.py), besides the inputs of the kinematic corrections, which
# Corrections.kinematicInputBranches adds. A variable that NanoAOD has for both electrons and
# muons is kept for both. A branch the input does not have (data, another NanoAOD
# version) is not stored; the analysis code reading it fails downstream. A new variable on a
# NanoAOD branch not listed here needs new anaTuples.
StoredBranches = {
    "Electron": [
        "pt",
        "eta",
        "phi",
        "mass",
        "charge",
        "deltaEtaSC",
        "superclusterEta",
        "dxy",
        "dz",
        "jetIdx",
        "miniPFRelIso_all",
        "mvaIso",
        "mvaIso_WP80",
        "mvaIso_WP90",
        "mvaNoIso",
        "mvaNoIso_WP80",
        "mvaNoIso_WP90",
        "pfRelIso03_all",
        "r9",
        "sip3d",
        "isPFcand",
        "genPartIdx",
    ],
    "Muon": [
        "pt",
        "eta",
        "phi",
        "mass",
        "charge",
        "highPtId",
        "isPFcand",
        "jetIdx",
        "looseId",
        "mediumId",
        "mediumPromptId",
        "miniIsoId",
        "miniPFRelIso_all",
        "mvaMuID_WP",
        "nTrackerLayers",
        "pfIsoId",
        "pfRelIso03_all",
        "pfRelIso04_all",
        "tightId",
        "tkRelIso",
        "bsConstrainedPt",
        "dxy",
        "dz",
        "sip3d",
        "genPartIdx",
    ],
    "Tau": [
        "pt",
        "eta",
        "phi",
        "mass",
        "decayMode",
        "dz",
        "idDeepTau2018v2p5VSe",
        "idDeepTau2018v2p5VSjet",
        "idDeepTau2018v2p5VSmu",
    ],
    "Jet": [
        "pt",
        "eta",
        "phi",
        "mass",
        "PNetRegPtRawCorr",
        "PNetRegPtRawCorrNeutrino",
        "PNetRegPtRawRes",
        "area",
        "btagPNetB",
        "btagPNetCvB",
        "btagPNetCvL",
        "btagPNetQvG",
        "btagPNetTauVJet",
        "btagUParTAK4B",
        "chEmEF",
        "chHEF",
        # chMultiplicity, neMultiplicity: inputs of the v15 (2024+) tight jet ID.
        "chMultiplicity",
        "genJetIdx",
        "hadronFlavour",
        "hfadjacentEtaStripsSize",
        "hfcentralEtaStripSize",
        "hfsigmaEtaEta",
        "hfsigmaPhiPhi",
        "jetId",
        "muEF",
        "muonSubtrFactor",
        "nConstituents",
        "nElectrons",
        "nMuons",
        "nSVs",
        "neEmEF",
        "neHEF",
        "neMultiplicity",
        "partonFlavour",
        "rawFactor",
    ],
    "FatJet": [
        "pt",
        "eta",
        "phi",
        "mass",
        "area",
        "genJetAK8Idx",
        "hadronFlavour",
        "jetId",
        "lsf3",
        "msoftdrop",
        "n2b1",
        "n3b1",
        "nConstituents",
        "particleNetWithMass_H4qvsQCD",
        "particleNetWithMass_HbbvsQCD",
        "particleNetWithMass_HccvsQCD",
        "particleNetWithMass_QCD",
        "particleNetWithMass_TvsQCD",
        "particleNetWithMass_WvsQCD",
        "particleNetWithMass_ZvsQCD",
        "particleNet_QCD",
        "particleNet_QCD0HF",
        "particleNet_QCD1HF",
        "particleNet_QCD2HF",
        "particleNet_XbbVsQCD",
        "particleNet_XccVsQCD",
        "particleNet_XggVsQCD",
        "particleNet_XqqVsQCD",
        "particleNet_XteVsQCD",
        "particleNet_XtmVsQCD",
        "particleNet_XttVsQCD",
        "particleNet_massCorr",
        "rawFactor",
        "subJetIdx1",
        "subJetIdx2",
        "tau1",
        "tau2",
        "tau3",
        "tau4",
    ],
    "SubJet": [
        "pt",
        "eta",
        "phi",
        "mass",
        "btagDeepB",
        "hadronFlavour",
        "nBHadrons",
        "nCHadrons",
        "rawFactor",
    ],
    "PuppiMET": ["pt", "phi", "sumEt"],
    "MET": ["pt", "phi"],
    "PFMET": ["pt", "phi"],
    "DeepMETResponseTune": ["pt", "phi"],
    "DeepMETResolutionTune": ["pt", "phi"],
    "Rho": ["fixedGridRhoFastjetAll"],
    "Flag": [
        "BadPFMuonDzFilter",
        "BadPFMuonFilter",
        "EcalDeadCellTriggerPrimitiveFilter",
        "ecalBadCalibFilter",
        "eeBadScFilter",
        "globalSuperTightHalo2016Filter",
        "goodVertices",
        "hfNoisyHitsFilter",
    ],
}


def getDefaultColumnsToSave(isData):
    colToSave = defaultColToSave.copy()
    if not isData:
        colToSave.extend(["Pileup_nTrueInt"])
    return colToSave


def defineLeptonVariables(dfw, leg_name, leg_idx, isData):
    def LegVar(
        var_name,
        var_expr,
        *,
        apply_cond=True,
        var_type=None,
        var_cond=None,
        default=0,
        append=True,
    ):
        define_expr = f"static_cast<{var_type}>({var_expr})" if var_type else var_expr
        if apply_cond:
            cond = f"HwwCandidate.leg_type.size() > {leg_idx}"
            if var_cond:
                cond = f"{cond} && ({var_cond})"
            full_define_expr = f"{cond} ? ({define_expr}) : {default}"
        else:
            if var_cond:
                raise ValueError("var_cond cannot be used if apply_cond is False")
            full_define_expr = define_expr
        full_name = f"{leg_name}_{var_name}"
        if append:
            dfw.DefineAndAppend(full_name, full_define_expr)
        else:
            dfw.Define(full_name, full_define_expr)

    LegVar(
        "idx",
        f"HwwCandidate.leg_index.at({leg_idx})",
        var_type="int",
        default=-1,
        append=False,
    )
    # Save the enum for now, type is used in many corrections
    LegVar("legType", f"HwwCandidate.leg_type.at({leg_idx})", default="Leg::none")
    # Save the lep* p4 and index directly to avoid using HwwCandidate in SF LUTs
    LegVar(
        "p4",
        f"HwwCandidate.leg_p4.at({leg_idx})",
        default="LorentzVectorM()",
        append=False,
    )

    for var in PtEtaPhiM:
        LegVar(var, f"{leg_name}_p4.{var}()", var_type="float", default="0.f")
    LegVar(
        "charge", f"HwwCandidate.leg_charge.at({leg_idx})", var_type="int", default="0"
    )

    for var_collection, extected_leg_type, expected_leg_name in EMuObservables:
        for var in var_collection:
            LegVar(
                f"{expected_leg_name}_{var}",
                f"{expected_leg_name}_{var}.at({leg_name}_idx)",
                var_cond=f"{leg_name}_legType == Leg::{extected_leg_type}",
                default="-1",
            )

    LegVar(
        "jetIdx",
        f"""int jet_idx = -1;
            if ({leg_name}_legType == Leg::e)
                jet_idx = Electron_jetIdx[{leg_name}_idx];
            if ({leg_name}_legType == Leg::mu)
                jet_idx = Muon_jetIdx[{leg_name}_idx];
            if (jet_idx >= Jet_p4.size())
                jet_idx = -1;
            return jet_idx;
        """,
        apply_cond=False,
        append=False,
    )

    # save pt and flavor of jet matching to leptons
    LegVar(
        "jet_pt",
        f"Jet_p4[{leg_name}_jetIdx].pt()",
        var_cond=f"{leg_name}_jetIdx >= 0",
        var_type="float",
        default="-1.f",
    )

    if not isData:
        for var in ["hadronFlavour", "partonFlavour"]:
            LegVar(
                f"jet_{var}",
                f"Jet_{var}[{leg_name}_jetIdx]",
                var_cond=f"{leg_name}_jetIdx >= 0",
                var_type="int",
                default="-1",
            )

        # save gen leptons matched to reco leptons
        # MatchGenLepton returns index of in genLetpons collection if match exists
        LegVar(
            f"gen_idx",
            f"MatchGenLepton({leg_name}_p4, genLeptons, 0.4)",
            var_type="int",
            default="-1",
            append=False,
        )
        LegVar(
            "gen_p4",
            f"LorentzVectorM(genLeptons.at({leg_name}_gen_idx).visibleP4())",
            var_cond=f"{leg_name}_gen_idx >= 0",
            default="LorentzVectorM()",
            append=False,
        )
        LegVar(
            f"gen_mother_p4",
            f"(*genLeptons.at({leg_name}_gen_idx).mothers().begin())->p4",
            var_cond=f"{leg_name}_gen_idx >= 0 && !genLeptons.at({leg_name}_gen_idx).mothers().empty()",
            default="LorentzVectorM()",
            append=False,
        )

        LegVar(
            f"gen_kind",
            f"genLeptons.at({leg_name}_gen_idx).kind()",
            var_cond=f"{leg_name}_gen_idx >= 0",
            var_type="int",
            default="-1",
        )
        LegVar(
            f"gen_motherPdgId",
            f"(*genLeptons.at({leg_name}_gen_idx).mothers().begin())->pdgId",
            var_cond=f"{leg_name}_gen_idx >= 0 && !genLeptons.at({leg_name}_gen_idx).mothers().empty()",
            var_type="int",
            default="0",
        )
        for var in PtEtaPhiM:
            LegVar(
                f"gen_mother_{var}",
                f"{leg_name}_gen_mother_p4.{var}()",
                var_type="float",
            )
            LegVar(
                f"gen_{var}",
                f"{leg_name}_gen_p4.{var}()",
                var_type="float",
            )


def defineExtraLeptonVariables(dfw):
    for var_collection, _, obj_name in EMuTauObservables:
        for var in PtEtaPhiM:
            dfw.DefineAndAppend(
                f"Extra{obj_name}_" + var,
                f"v_ops::{var}({obj_name}_p4[Extra{obj_name}_sel])",
            )

        for var in var_collection:
            dfw.DefineAndAppend(
                f"Extra{obj_name}_" + var, f"{obj_name}_{var}[Extra{obj_name}_sel]"
            )


def defineCentralJetVariables(dfw, isData):
    # save all selected reco jets
    dfw.Define("centralJet_idx", "CreateIndexes(Sum(Jet_sel))")
    existing_cols = {str(c) for c in dfw.df.GetColumnNames()}
    sort_score = (
        "Jet_btagUParTAK4B" if "Jet_btagUParTAK4B" in existing_cols else "Jet_btagPNetB"
    )
    dfw.Define(
        "centralJet_idxSorted", f"ReorderObjects({sort_score}[Jet_sel], centralJet_idx)"
    )
    for var in PtEtaPhiM:
        name = f"centralJet_{var}"
        dfw.DefineAndAppend(
            name, f"Take(v_ops::{var}(Jet_p4[Jet_sel]), centralJet_idxSorted)"
        )

    # save gen jets matched to selected reco jets
    if not isData:
        dfw.Define(
            "centralJet_matchedGenJetIdx",
            f"Take(Jet_genJetIdx[Jet_sel], centralJet_idxSorted)",
        )
        for var in PtEtaPhiM:
            dfw.DefineAndAppend(
                f"centralJet_matchedGenJet_{var}",
                f"TakeAndCast(v_ops::{var}(GenJet_p4), centralJet_matchedGenJetIdx, 0.f)",
            )

        dfw.Define(
            "GenJet_TrueBjetTag",
            "FindTwoJetsClosestToMPV(125.0, GenJet_p4, GenJet_hadronFlavour == 5)",
        )

        for var in JetObservablesMC + ["TrueBjetTag"]:
            dfw.DefineAndAppend(
                f"centralJet_matchedGenJet_{var}",
                f"Take(GenJet_{var}, centralJet_matchedGenJetIdx, std::decay_t<decltype(GenJet_{var})>::value_type(0))",
            )

    reco_jet_obs = list(JetObservables)
    if not isData:
        reco_jet_obs.extend(JetObservablesMC)
    existing_cols = {str(c) for c in dfw.df.GetColumnNames()}
    reco_jet_obs = [v for v in reco_jet_obs if f"Jet_{v}" in existing_cols]
    for jet_obs in reco_jet_obs:
        dfw.DefineAndAppend(
            f"centralJet_{jet_obs}",
            f"Take(Jet_{jet_obs}[Jet_sel], centralJet_idxSorted)",
        )


def defineFatJetVariables(dfw, isData):
    dfw.Define(
        "SelectedFatJet_idx",
        "CreateIndexes(Sum(FatJet_sel))",
    )
    dfw.Define(
        "SelectedFatJet_idxSorted",
        "ReorderObjects(FatJet_particleNetWithMass_HbbvsQCD[FatJet_sel], SelectedFatJet_idx)",
    )

    fatjet_obs = list(FatJetObservables)
    if not isData:
        fatjet_obs.extend(FatJetObservablesMC)
    existing_cols = {str(c) for c in dfw.df.GetColumnNames()}
    fatjet_obs = [v for v in fatjet_obs if f"FatJet_{v}" in existing_cols]

    for var in PtEtaPhiM:
        dfw.DefineAndAppend(
            f"SelectedFatJet_{var}",
            f"TakeAndCast(v_ops::{var}(FatJet_p4[FatJet_sel]), SelectedFatJet_idxSorted, 0.f)",
        )
    for var in fatjet_obs:
        dfw.DefineAndAppend(
            f"SelectedFatJet_{var}",
            f"Take(FatJet_{var}[FatJet_sel], SelectedFatJet_idxSorted)",
        )
    # The soft-drop mass of this tree: the mass of the subjets with the current JEC and the JES/JER shift of
    # the tree (FLAF SelectRecoP4, Corrections jet.py). The NanoAOD FatJet_msoftdrop is not stored: it carries
    # the JEC of the MiniAOD step, 6-14% low for 2023 data NanoAODv12.
    dfw.DefineAndAppend(
        "SelectedFatJet_softDropMass",
        "Take(FatJet_softDropMass[FatJet_sel], SelectedFatJet_idxSorted)",
    )
    subjet_obs = list(SubJetObservables)
    if not isData:
        subjet_obs.extend(SubJetObservablesMC)
    existing_cols = {str(c) for c in dfw.df.GetColumnNames()}
    subjet_obs = [v for v in subjet_obs if f"SubJet_{v}" in existing_cols]
    for subJetIdx in [1, 2]:
        dfw.Define(
            f"SelectedFatJet_subJetIdx{subJetIdx}",
            f"Take(FatJet_subJetIdx{subJetIdx}[FatJet_sel], SelectedFatJet_idxSorted)",
        )
        dfw.DefineAndAppend(
            f"SelectedFatJet_SubJet{subJetIdx}_isValid",
            f"SelectedFatJet_subJetIdx{subJetIdx} >= 0",
        )
        for var in subjet_obs:
            dfw.DefineAndAppend(
                f"SelectedFatJet_SubJet{subJetIdx}_{var}",
                f"Take(SubJet_{var}, SelectedFatJet_subJetIdx{subJetIdx}, std::decay_t<decltype(SubJet_{var})>::value_type(0))",
            )


def defineForwardJetVariables(dfw, isData):
    for var in PtEtaPhiM:
        dfw.DefineAndAppend(
            f"ForwardJet_{var}", f"v_ops::{var}(Jet_p4[ForwardJet_sel])"
        )
    if not isData:
        for var in JetObservablesMC:
            dfw.DefineAndAppend(f"ForwardJet_{var}", f"Jet_{var}[ForwardJet_sel]")


def defineMETVariables(dfw, met_type):
    dfw.DefineAndAppend(
        f"{met_type}_pt_nano", f"static_cast<float>({met_type}_p4_nano.pt())"
    )
    dfw.DefineAndAppend(
        f"{met_type}_phi_nano", f"static_cast<float>({met_type}_p4_nano.phi())"
    )

    dfw.RedefineAndAppend(f"{met_type}_pt", f"static_cast<float>({met_type}_p4.pt())")
    dfw.RedefineAndAppend(f"{met_type}_phi", f"static_cast<float>({met_type}_p4.phi())")


def defineSignalVariables(dfw):
    # save gen H->VV
    dfw.Define(
        "H_to_VV",
        """GetGenHVVCandidate(event, genLeptons, GenPart_pdgId, GenPart_daughters, GenPart_statusFlags, GenPart_pt, GenPart_eta, GenPart_phi, GenPart_mass, GenJet_p4, true)""",
    )
    for var in PtEtaPhiM:
        dfw.DefineAndAppend(
            f"genHVV_{var}", f"static_cast<float>(H_to_VV.cand_p4.{var}())"
        )

    # save gen level vector bosons from H->VV
    for boson in [1, 2]:
        name = f"genV{boson}"
        dfw.DefineAndAppend(
            f"{name}_pdgId", f"GenPart_pdgId[ H_to_VV.legs[{boson - 1}].index ]"
        )
        for var in PtEtaPhiM:
            dfw.DefineAndAppend(
                f"{name}_{var}",
                f"static_cast<float>(H_to_VV.legs[{boson - 1}].cand_p4.{var}())",
            )

    # save gen level products of vector boson decays (prod - index of product (quark, leptons or neutrinos))
    for boson in [1, 2]:
        for prod in [1, 2]:
            name = f"genV{boson}prod{prod}"
            for var in PtEtaPhiM:
                dfw.DefineAndAppend(
                    f"{name}_{var}",
                    f"static_cast<float>(H_to_VV.legs[{boson - 1}].leg_p4[{prod - 1}].{var}())",
                )
                dfw.DefineAndAppend(
                    f"{name}_vis_{var}",
                    f"static_cast<float>(H_to_VV.legs[{boson - 1}].leg_vis_p4[{prod - 1}].{var}())",
                )
            dfw.DefineAndAppend(
                f"{name}_legType",
                f"static_cast<int>(H_to_VV.legs[{boson - 1}].leg_kind[{prod - 1}])",
            )
            dfw.DefineAndAppend(
                f"{name}_pdgId",
                f"GenPart_pdgId[ H_to_VV.legs.at({boson - 1}).leg_index.at({prod - 1}) ]",
            )

    # save gen level H->bb
    dfw.Define(
        "H_to_bb",
        """GetGenHBBCandidate(event, GenPart_pdgId, GenPart_daughters, GenPart_statusFlags, GenPart_pt, GenPart_eta, GenPart_phi, GenPart_mass, GenJet_p4, false)""",
    )
    for var in PtEtaPhiM:
        dfw.DefineAndAppend(
            f"genHbb_{var}", f"static_cast<float>(H_to_bb.cand_p4.{var}())"
        )

    # save gen level b quarks
    for b_quark in [1, 2]:
        name = f"genb{b_quark}"
        for var in PtEtaPhiM:
            dfw.DefineAndAppend(
                f"{name}_{var}",
                f"static_cast<float>(H_to_bb.leg_p4[{b_quark - 1}].{var}())",
            )
            dfw.DefineAndAppend(
                f"{name}_vis_{var}",
                f"static_cast<float>(H_to_bb.leg_vis_p4[{b_quark - 1}].{var}())",
            )


def defineGenVariables(dfw, dataset_cfg):
    """Gen-level variables, defined before the event selection.

    The MC observables are stored. The information the process declares with `genInfo` is
    computed from GenPart by the analysis stages (defineTTVariables); here it is defined in memory
    only, for the weights of this stage.
    """
    for var in MCObservables:
        if isinstance(var, tuple):
            var_orig_name, var_new_name = var
            dfw.DefineAndAppend(var_new_name, var_orig_name)
        else:
            dfw.colToSave.append(var)

    gen_info = dataset_cfg.get("process_cfg", {}).get("genInfo", [])
    unknown = set(gen_info) - {"TT"}
    if unknown:
        raise RuntimeError(
            f"genInfo {sorted(unknown)} for process '{dataset_cfg.get('process_name')}' "
            "is not implemented in anaTupleDef."
        )
    if "TT" in gen_info:
        # In memory only, for the top-pt weight of this stage; the analysis stages compute them
        # from the stored GenPart (defineTTVariables).
        defineTTVariables(dfw)


def defineTTVariables(dfw):
    """TT: the scalar TTInfo_nLeptonicW, and a genTop collection ordered {top, anti-top} with the
    last-copy top, its b quark and its W's charged lepton (pt/eta/phi/mass, no b mass), plus the
    lepton's GenLepton::Kind (-1 if hadronic). Needs genLeptons."""
    import os

    from FLAF.Common.Utilities import DeclareHeader

    flaf_dir = os.path.dirname(
        os.path.dirname(os.path.abspath(CommonBaseline.__file__))
    )
    DeclareHeader(os.path.join(flaf_dir, "include", "GenProcess", "TT.h"))
    dfw.Define(
        "TTInfo",
        "gen_process::tt::identify(GenPart_pdgId, GenPart_statusFlags,"
        " GenPart_genPartIdxMother, GenPart_pt, GenPart_eta, GenPart_phi,"
        " GenPart_mass)",
    )
    # What the TT stitcher selects on (FLAF/Processors/MCStitchingTT.py).
    dfw.Define("TTInfo_nLeptonicW", "TTInfo.nLeptonicW()")
    for slot in [0, 1]:
        dfw.Define(
            f"genTop_lep{slot}_p4",
            "reco_tau::gen_truth::lastCopyP4ByGenPartIndex(genLeptons,"
            f" TTInfo.lep_index[{slot}])",
        )
    # The per-top arrays must not share the TTInfo_ prefix with the scalar count:
    # FuseAnaTuples stores all columns of one prefix as one collection.
    p4s = {
        "genTop": ("TTInfo.top_p4[0]", "TTInfo.top_p4[1]"),
        "genTop_b": ("TTInfo.b_p4[0]", "TTInfo.b_p4[1]"),
        "genTop_lep": ("genTop_lep0_p4", "genTop_lep1_p4"),
    }
    for prefix, (from_top, from_antitop) in p4s.items():
        for var in PtEtaPhiM:
            if prefix == "genTop_b" and var == "mass":
                continue  # always zero in NanoAOD
            dfw.Define(
                f"{prefix}_{var}",
                f"ROOT::VecOps::RVec<float>{{static_cast<float>({from_top}.{var}()),"
                f" static_cast<float>({from_antitop}.{var}())}}",
            )
    dfw.Define(
        "genTop_lep_gen_kind",
        "ROOT::VecOps::RVec<int>{"
        "reco_tau::gen_truth::kindByGenPartIndex(genLeptons, TTInfo.lep_index[0]),"
        " reco_tau::gen_truth::kindByGenPartIndex(genLeptons, TTInfo.lep_index[1])}",
    )


# The signal entries of the physics models, by whether their decay has an H->VV, which
# defineSignalVariables reconstructs at gen level. A signal in neither set is refused.
signals_with_hvv = {
    "GluGluToRadion_bbWW_1L",
    "GluGluToRadion_bbWW_2L",
    "GluGluToBulkGraviton_bbWW_1L",
    "GluGluToBulkGraviton_bbWW_2L",
    "XtoHHto2B2W_SingleLepton_DNN",
    "custom_CI_Signal",
    "custom_CI_Signal_SL",
}
signals_without_hvv = {
    "GluGluToRadion_bbTauTau",
    "GluGluToBulkGraviton_bbTauTau",
}

current_dataset = None


def store_trigger_paths(df, trigger_dict, isData):
    """df with every HLT path of triggers.yaml that applies to the sample, and their names: the
    trigger matching is made downstream. A path a data file's HLT menu does not have did not fire
    (false), so every file of a dataset has the same columns for the merge; in MC a missing path is
    an error, as in FLAF's trigger selection."""
    paths = []
    for entry in trigger_dict.values():
        for key in ["path", "path_data" if isData else "path_MC"]:
            for path in entry.get(key, []):
                if not df.HasColumn(path):
                    if not isData:
                        raise RuntimeError(f"HLT path {path} is not in the input.")
                    df = df.Define(path, "false")
                if path not in paths:
                    paths.append(path)
    return df, paths


def hasGenHVV(setup, dataset_name):
    """Whether the dataset is a signal whose decay has an H->VV (defineSignalVariables)."""
    original = setup.original_process(setup.datasets[dataset_name]["process_name"])
    if setup.phys_model.listed_process_type(original) != "signals":
        return False
    if original not in signals_with_hvv | signals_without_hvv:
        raise RuntimeError(
            f"Signal '{original}' of dataset '{dataset_name}' is in neither"
            " signals_with_hvv nor signals_without_hvv."
        )
    return original in signals_with_hvv


def check_every_source_computed(setup):
    """The anaTuple stores the NanoAOD inputs, not shifted objects, so a shape source that is not
    computed downstream would get a tree without its shift."""
    variations = KinematicVariations.KinematicVariations(
        setup.global_params, setup.weights_config
    )
    sources = ["Central"] + variations.consumed
    not_computed = [s for s in sources if not variations.is_computed(s)]
    if not_computed:
        raise RuntimeError(
            f"The shape sources {not_computed} are not in kinematic_variations.compute: the "
            "anaTuple stores the NanoAOD inputs, so every source is computed downstream."
        )


def Initialize(setup, dataset_name):
    global current_dataset
    check_every_source_computed(setup)
    current_dataset = dataset_name
    # Raises for a signal in neither set before the production, not later at HistTuple.
    hasGenHVV(setup, dataset_name)


def addAllVariables(
    dfw,
    syst_name,
    isData,
    trigger_class,
    lepton_legs,
    isSignal,
    applyTriggerFilter,
    global_params,
    channels,
    dataset_cfg,
    *,
    corrections,
):
    """AnaTuple production: the preselection of anaTuple.selection, and the branches the analysis
    reads. Every selection a kinematic variation changes is made downstream
    (defineAnalysisSelection), on the variation computed there."""
    if current_dataset is None:
        raise RuntimeError(
            "anaTupleDef.Initialize(setup, dataset_name) was not called."
        )
    selection = anaTupleParam(global_params, "selection")
    for obj in ["Electron", "Muon"]:
        dfw.Define(
            f"n{obj}Loose", f"static_cast<int>(Sum({selection['loose_id'][obj]}))"
        )
    for cut in selection_cuts(selection, current_dataset, dataset_cfg):
        if cut == "active_triggers":
            paths = active_trigger_paths(
                global_params, trigger_class.trigger_dict, isData
            )
            dfw.df = define_active_trigger_or(dfw.df, paths, isData, "HLT_active")
            dfw.Filter("HLT_active", "active triggers")
        else:
            dfw.Filter(selection["cuts"][cut], cut)

    stored = [
        f"{obj}_{var}"
        for obj, variables in StoredBranches.items()
        for var in variables
        if dfw.df.HasColumn(f"{obj}_{var}")
    ]
    stored += [
        f"{obj}{var}"
        for obj, variables in StoredBranches.items()
        for var in variables
        if not dfw.df.HasColumn(f"{obj}_{var}") and dfw.df.HasColumn(f"{obj}{var}")
    ]
    dfw.df, paths = store_trigger_paths(dfw.df, trigger_class.trigger_dict, isData)
    stored += paths
    # The inputs of the kinematic variations computed downstream: missing ones stop here.
    required = KinematicVariations.standard_input_columns(
        corrections, global_params, isData
    )
    missing = [
        c for c in required if not any(dfw.df.HasColumn(a) for a in c.split("|"))
    ]
    if missing:
        raise RuntimeError(f"The input lacks {missing}, which the variations need.")
    for column in required:
        stored += [a for a in column.split("|") if dfw.df.HasColumn(a)]
    if not isData:
        defined = {str(c) for c in dfw.df.GetDefinedColumnNames()}
        input_columns = sorted(
            str(c) for c in dfw.df.GetColumnNames() if str(c) not in defined
        )
        stored += [
            c
            for c in input_columns
            if any(c.startswith(f"{coll}_") for coll in StoredGenCollections)
        ]
    for column in stored:
        if column not in dfw.colToSave:
            dfw.colToSave.append(column)


def defineAnalysisSelection(
    dfw,
    syst_name,
    isData,
    trigger_class,
    lepton_legs,
    global_params,
    channels,
    *,
    corrections,
):
    """The selection made on every variation downstream (AnalysisCache, HistTuple), after the
    variation interface: the jet veto map, the HWW candidate, extra leptons, jets, MET, and the
    trigger matching on the stored trigger objects."""
    print(f"Adding variables for {syst_name}")
    dfw.Apply(
        corrections.JetVetoMap.GetJetVetoMap
    )  # Must init JetVetoMap before applying
    dfw.Apply(
        CommonBaseline.ApplyJetVetoMap,
        apply_filter=True,
        defineElectronCleaning=True,
        isV12=global_params["nano_version"] == "v12",
    )
    dfw.Apply(corrections.jet.getEnergyResolution)
    dfw.Apply(corrections.btag.getWPid, "Jet")

    dfw.Apply(AnaBaseline.selectHWW, selected_channels=channels)

    dfw.DefineAndAppend("channelId", "static_cast<int>(HwwCandidate.channel())")
    for leg_idx, leg_name in enumerate(lepton_legs):
        defineLeptonVariables(dfw, leg_name, leg_idx, isData)

    dfw.Apply(AnaBaseline.selectExtraLeptons)
    defineExtraLeptonVariables(dfw)

    dfw.Apply(
        AnaBaseline.selectJets,
        min_n_effective_jets_SL=global_params["jetSelection"][
            "min_n_effective_jets_SL"
        ],
        min_n_effective_jets_DL=global_params["jetSelection"][
            "min_n_effective_jets_DL"
        ],
        era=global_params["era"],
    )

    defineCentralJetVariables(dfw, isData)
    defineFatJetVariables(dfw, isData)
    defineForwardJetVariables(dfw, isData)
    defineMETVariables(dfw, global_params["met_type"])

    if trigger_class is not None:
        hltBranches = dfw.Apply(trigger_class.ApplyTriggers, lepton_legs, isData, False)
        dfw.colToSave.extend(hltBranches)
