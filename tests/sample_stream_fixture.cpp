// CPU stdin fixture: drive the production sampler with fixed distributions.
#include "generation_request.hpp"
#include <iostream>

int main() {
    std::cout << "CAPS delta_prompt sample_penalties sample_history sample_rng_resume\nREADY" << std::endl;
    std::vector<int64_t> previous;
    std::string line;
    while (std::getline(std::cin, line) && line != "QUIT") {
        q4_ipc::Fields fields{line};
        auto cmd = fields.next();
        q4_ipc::GenRequest req;
        if (const char* err = req.parse(cmd, fields, {}, previous, true, true)) {
            std::cout << "ERR " << err << std::endl;
            continue;
        }
        previous = req.prompt;
        q4_sample::SamplingRng rng(req.sample);
        std::vector<int64_t> ids;
        for (int i = 0; i < req.max_new; ++i) {
            const size_t pos = req.sample.generated_suffix + i;
            q4_sample::SampleDist dist{2, {65, 66}, {0.5f, 0.5f}};
            if (pos % 3 == 0) dist = {1, {pos ? 67 : 248069}, {1.0f}};
            ids.push_back(q4_sample::sample_from_dist(dist, rng));
        }
        rng.emit(ids.data(), ids.size());
        std::cout << "DONE " << ids.size() << " 1 1 1" << std::endl;
    }
}
