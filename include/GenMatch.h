#pragma once

#include <vector>

#include <ROOT/RVec.hxx>

#include "FLAF/include/GenLepton.h"

// The generator lepton matched to each reconstructed lepton (MatchGenLepton, dR < 0.4), stored per
// object at AnaTuple production so that the leg variables downstream need no GenPart. The match
// uses the direction only, which no kinematic correction changes.
namespace hh_bbww::gen_match {
    using GenLeptons = std::vector<reco_tau::gen_truth::GenLepton>;

    inline ROOT::RVec<int> Kind(const ROOT::RVec<int>& gen_idx, const GenLeptons& genLeptons) {
        ROOT::RVec<int> result(gen_idx.size(), -1);
        for (size_t n = 0; n < gen_idx.size(); ++n) {
            if (gen_idx[n] >= 0)
                result[n] = static_cast<int>(genLeptons.at(gen_idx[n]).kind());
        }
        return result;
    }

    inline ROOT::RVec<int> MotherPdgId(const ROOT::RVec<int>& gen_idx, const GenLeptons& genLeptons) {
        ROOT::RVec<int> result(gen_idx.size(), 0);
        for (size_t n = 0; n < gen_idx.size(); ++n) {
            if (gen_idx[n] >= 0 && !genLeptons.at(gen_idx[n]).mothers().empty())
                result[n] = static_cast<int>((*genLeptons.at(gen_idx[n]).mothers().begin())->pdgId);
        }
        return result;
    }

    // component: 0 pt, 1 eta, 2 phi, 3 mass of the visible p4 (mother = false) or of the first mother.
    inline ROOT::RVec<float> P4Component(const ROOT::RVec<int>& gen_idx,
                                         const GenLeptons& genLeptons,
                                         bool mother,
                                         int component) {
        ROOT::RVec<float> result(gen_idx.size(), 0.f);
        for (size_t n = 0; n < gen_idx.size(); ++n) {
            if (gen_idx[n] < 0)
                continue;
            const auto& genLepton = genLeptons.at(gen_idx[n]);
            if (mother && genLepton.mothers().empty())
                continue;
            const LorentzVectorM p4 =
                mother ? LorentzVectorM((*genLepton.mothers().begin())->p4) : LorentzVectorM(genLepton.visibleP4());
            const double value = component == 0   ? p4.pt()
                                 : component == 1 ? p4.eta()
                                 : component == 2 ? p4.phi()
                                                  : p4.mass();
            result[n] = static_cast<float>(value);
        }
        return result;
    }
}  // namespace hh_bbww::gen_match
