
const IS_GOOGLE_CLOUD = !Sys.iswindows() 
const REQUIRED_PACKAGES = ["Distributions", "Random", "JuMP", "OSQP", "LinearAlgebra", "Plots", "Distributed", "Dates", "GameTheory", "MathOptInterface", "Printf"]

if IS_GOOGLE_CLOUD
    #
    # I was having some issues with PyCall on Google Cloud, so I added this to the top of the script. 
    # Basically, I'm aggresively ensuring the LD_LIBRARY_PATH includes the lib directory of the Julia installation.
    # Before attempting to load in all the packages.
    #
    ENV["LD_LIBRARY_PATH"] = Sys.BINDIR * "/../lib:" * get(ENV, "LD_LIBRARY_PATH", "")
    println("LD_LIBRARY_PATH set to: ", ENV["LD_LIBRARY_PATH"])
    ENV["PYTHON"] = "/home/peterhdonahue/miniconda/envs/pyjulia/bin/python"  # Replace with your actual Python path

    using Pkg

    println("Precompiling OpenSSL_jll...")
    Pkg.precompile("OpenSSL_jll")  

    println("Building OpenSSL_jll...")
    Pkg.build("OpenSSL_jll")

    println("Building PyCall...")
    Pkg.build("PyCall")

    # Load packages one by one and check for errors
    for pkg in REQUIRED_PACKAGES
        try
            println("Loading package: ", pkg)
            eval(Meta.parse("using " * pkg))  # Dynamically load the package
            println("Package ", pkg, " loaded successfully.")
        catch e
            println("Error loading package ", pkg, ": ", e)
            break  # Stop loading if an error occurs
        end
    end

    #Attempt to load PyCall Last:
    try
        println("Loading PyCall...")
        using PyCall
        println("PyCall loaded successfully.")

        println("Importing pygambit...")
        pyimport("pygambit")
        println("pygambit imported successfully!")
        println("Importing numpy...")
        pyimport("numpy")
        println("numpy imported successfully!")
    catch e
        println("Error loading PyCall, pygambit or numpy: ", e)
    end
end

import Pkg; Pkg.add(REQUIRED_PACKAGES)

using Distributed
using JuMP, OSQP, Dates

println(now())

if IS_GOOGLE_CLOUD
    const NW = 100
    println("Running on Google Cloud, using $(NW) procs")
else
    const NC = Sys.CPU_THREADS
    const NW = max(1, floor(Int, NC * 3/4))
    println("Not running on Google Cloud, dynamic processor determination = $(NW)")
end

if NW > 1
    addprocs(NW-1)
    println("Added $(NW-1) workers")
    @everywhere using JuMP, OSQP
end

@everywhere begin  
    using PyCall
end

@everywhere begin
    using Random, Distributions, PyCall, LinearAlgebra, GameTheory


    const PLAYERS = 3
    const rho = 0.1
    const z_crit = 2.73    
    const Sigma = [1.0 rho rho; rho 1.0 rho; rho rho 1.0]
    const mvnormal = MvNormal(zeros(PLAYERS), Sigma)
    const tuple_outcomes = collect(Iterators.product(0:1,0:1,0:1))
    const possible_outcomes = [(0,0,0),(0,0,1),(0,1,0),(0,1,1),(1,0,0),(1,0,1),(1,1,0),(1,1,1)]
    
    const np = pyimport("numpy")    
    const pygambit = pyimport("pygambit")

    py"""
    import numpy as np
    import pygambit

    def find_psne_pygambit(u1, u2, u3):
        game = pygambit.Game.from_arrays(u1, u2, u3)
        eqs = []
        players = game.players
        # Note: Python indexes from 0
        s1, s2, s3 = players[0].strategies[0], players[1].strategies[0], players[2].strategies[0]
        for sol in pygambit.nash.enumpure_solve(game, use_strategic=True).equilibria:
            m1 = sol[players[0]]
            m2 = sol[players[1]]
            m3 = sol[players[2]]
            p1 = m1[s1]
            p2 = m2[s2]
            p3 = m3[s3]
            a1 = 0 if p1 == 1 else 1
            a2 = 0 if p2 == 1 else 1
            a3 = 0 if p3 == 1 else 1
            eqs.append((a1, a2, a3))
        return eqs
    """
    function find_psne_pygambit(x::Vector{Float64}, eps::Vector{Float64}, beta::Float64, delta::Float64)
        u1 = zeros(Int, 2, 2, 2)
        u2 = zeros(Int, 2, 2, 2)
        u3 = zeros(Int, 2, 2, 2)
        for (a1, a2, a3) in tuple_outcomes
            net1 = a1 == 1 ? x[1]*beta + delta*(a2+a3) + eps[1] : 0.0
            net2 = a2 == 1 ? x[2]*beta + delta*(a1+a3) + eps[2] : 0.0
            net3 = a3 == 1 ? x[3]*beta + delta*(a1+a2) + eps[3] : 0.0
            u1[a1+1, a2+1, a3+1] = net1 > 0 ? 1 : -1
            u2[a1+1, a2+1, a3+1] = net2 > 0 ? 1 : -1
            u3[a1+1, a2+1, a3+1] = net3 > 0 ? 1 : -1
        end
        # Call the Python helper function directly.
        eqs_py = py"find_psne_pygambit"(np.array(u1), np.array(u2), np.array(u3))
        # Convert using Julia's 1-indexing.
        return [ (eq[1], eq[2], eq[3]) for eq in eqs_py ]
    end

    function compute_bounds_single(theta::Tuple{Float64,Float64}, x::Vector{Float64}, M_inner::Int)
        beta, delta = theta
        ucnt = Dict(o=>0.0 for o in tuple_outcomes)
        pcnt = Dict(o=>0.0 for o in tuple_outcomes)
        for i in 1:M_inner
            eps = rand(mvnormal)
            eqs = find_psne_pygambit(x, eps, beta, delta)
            
            if length(eqs) == 1
                ucnt[eqs[1]] += 1.0
                pcnt[eqs[1]] += 1.0
            else
                for o in tuple_outcomes
                    pcnt[o] += in(o, eqs) ? 1.0 : 0.0
                end
            end
        end
        for o in tuple_outcomes
            ucnt[o] /= M_inner
            pcnt[o] /= M_inner
        end
        return ucnt, pcnt
    end

    # newly added simulate_dataset
    function simulate_dataset(beta::Float64, delta::Float64, T::Int)
        data = NTuple{3,Int}[]
        for t in 1:T
            while true
                x = rand(Uniform(-1,1), PLAYERS)
                eps = rand(mvnormal)
                eqs = find_psne_pygambit(x, eps, beta, delta)
                if !isempty(eqs)
                    push!(data, eqs[rand(1:length(eqs))])
                    break
                end
            end
        end
        return data
    end

    # =============================================================================================
    # === Sharp Bounds Code
    # =============================================================================================
    function selector_prob_bound(K::Vector{NTuple{3,Int}},
                theta::Tuple{Float64,Float64},
                x_list::Vector{Vector{Float64}},
                M::Int;
                rng::AbstractRNG = Random.default_rng())
        
        tuple_outcomes = [(0,0,0),(1,0,0),(0,1,0),(1,1,0),
                (0,0,1),(1,0,1),(0,1,1),(1,1,1)]
        beta, delta = theta
        tot_hits = 0
        tot_draw = 0
        sigma = fill(rho, 3, 3);  sigma[diagind(sigma)] .= 1.0
        mvn   = MvNormal(sigma)

        for x in x_list
            for _ in 1:M
                epsilon = rand(rng, mvn)
                has_eq_in_K = false
                @inbounds for prof in tuple_outcomes
                    y1,y2,y3 = prof
                    br1 = (x[1]*beta + delta*(y2+y3) + epsilon[1] >= 0) ? 1 : 0
                    br2 = (x[2]*beta + delta*(y1+y3) + epsilon[2] >= 0) ? 1 : 0
                    br3 = (x[3]*beta + delta*(y1+y2) + epsilon[3] >= 0) ? 1 : 0
                    if   (y1==br1) & (y2==br2) & (y3==br3)
                        if prof in K
                            has_eq_in_K = true
                            break
                        end
                    end
                end
                tot_hits += has_eq_in_K
                tot_draw += 1
            end
        end
        return tot_hits / tot_draw
    end
    function all_nonempty_subsets(v; rev::Bool = false)
        K = length(v)
        mask_range = rev ? ((2^K - 1):-1:1) : (1:(2^K - 1))
        return ( [v[i] for i in 1:K if (mask >>> (i - 1)) & 1 == 1]
                 for mask in mask_range )
    end
    # =============================================================================================
    # =============================================================================================

    function cox_shi_test(data_outcomes::Vector{NTuple{3,Int}},
                          data_covariates::Vector{Vector{Float64}},
                          theta::Tuple{Float64,Float64},
                          alpha::Float64;
                          debug::Bool = false,
                          M_inner::Int = 20_000,
                          add_sharp_bounds::Bool = false)
    
        n = length(data_outcomes)                              
        tuple_outcomes = [(0,0,0),(1,0,0),(0,1,0),(1,1,0),
                          (0,0,1),(1,0,1),(0,1,1),(1,1,1)]
        K = length(tuple_outcomes)
        counts = Dict(o => 0 for o in tuple_outcomes)
        for o in data_outcomes
            counts[o] += 1
        end
        P_obs = Dict(o => counts[o] / n for o in tuple_outcomes)
        p_obs_vec = [P_obs[o] for o in tuple_outcomes]
        P_min, P_max = compute_bounds(theta, data_covariates; M_inner = M_inner)
        pmin_vec = [P_min[o] for o in tuple_outcomes]
        pmax_vec = [P_max[o] for o in tuple_outcomes]
        V = zeros(K, K)
        for i in 1:K, j in 1:K
            pi, pj = p_obs_vec[i], p_obs_vec[j]
            V[i,j] = (i == j ? pi*(1 - pi) : -pi*pj)  + 1e-8  
        end
        Vi   = pinv(Symmetric(V))             
        Qmat = n * Symmetric(Vi)          
        model = Model(OSQP.Optimizer)
        set_silent(model)
    
        @variable(model, mu[o in tuple_outcomes] >= 0)
        @constraint(model, sum(mu[o] for o in tuple_outcomes) == 1)

        if add_sharp_bounds
            for K in all_nonempty_subsets(tuple_outcomes; rev=true)
                sel_bound = selector_prob_bound(K, theta, data_covariates, M_inner)
                @constraint(model, sum(mu[o] for o in K) <= sel_bound)
            end
        end

        for o in tuple_outcomes
            @constraint(model, mu[o] >= P_min[o])
            @constraint(model, mu[o] <= P_max[o])
        end
    
        @expression(model, diff[o in tuple_outcomes], P_obs[o] - mu[o])
    
        @objective(model, Min,
            sum(diff[o1] * Qmat[i1,i2] * diff[o2]
                  for (i1, o1) in enumerate(tuple_outcomes),
                      (i2, o2) in enumerate(tuple_outcomes)) )
    
        optimize!(model)
        @assert termination_status(model) == MOI.OPTIMAL "QP did not solve"
        mu_hat_vec = [value(mu[o]) for o in tuple_outcomes]
        lambda_vec = p_obs_vec .- mu_hat_vec                    
    
        Tn   = n * (lambda_vec' * Vi * lambda_vec)
        tol = 0.5/n
        binds = [abs(mu_hat_vec[i] - pmin_vec[i]) < tol ||
                 abs(mu_hat_vec[i] - pmax_vec[i]) < tol   for i in 1:K]
        df    = max(count(binds), 1)                  
        
        crit   = quantile(Chisq(df), 1 - alpha)
        reject = Tn > crit
    
        crit   = quantile(Chisq(df), 1 - alpha)
        reject = Tn > crit
    
        if debug
            @info "=== Diagnostic: empirical vs model bounds ==="
            for o in tuple_outcomes
                @info "$o => (emp=$(round(P_obs[o],digits=4))," *
                      " lo=$(round(P_min[o],digits=4))," *
                      " hi=$(round(P_max[o],digits=4)))"
            end
            @info "(β,δ)=$(theta):  Tn=$(round(Tn,digits=3)), df=$df," *
                  " crit=$(round(crit,digits=3)), reject=$reject"
        end

        return (Tn = Tn, df = df, crit = crit,
                reject = reject, mu_hat_vec = mu_hat_vec) 
    end

    function compute_bounds(theta::Tuple{Float64,Float64}, x_list::Vector{Vector{Float64}}; M_inner=20_000)
        parts = pmap(x -> compute_bounds_single(theta, x, M_inner), x_list)
        Pmin = Dict(o => 0.0 for o in tuple_outcomes)
        Pmax = Dict(o => 0.0 for o in tuple_outcomes)
        for (mn, mx) in parts, o in tuple_outcomes
            Pmin[o] += mn[o]
            Pmax[o] += mx[o]
        end
        n = length(x_list)
        for o in tuple_outcomes
            Pmin[o] /= n
            Pmax[o] /= n
        end
        return Pmin, Pmax
    end

    # =============================================================================================
    # =============================================================================================
    function estimate_bounds(beta::Float64, delta::Float64; M::Int=20_000)
        possible_counts = Dict{NTuple{3, Int}, Int}(y => 0 for y in possible_outcomes)
        unique_counts = Dict{NTuple{3, Int}, Int}(y => 0 for y in possible_outcomes)

        draws_with_eq = 0
        for i in 1:M
            x = rand(Uniform(-1, 1), 3)
            eps = rand(mvnormal)
            psne_list = find_psne_pygambit(x, eps, beta, delta)
            if isempty(psne_list)
                continue  
            end
            draws_with_eq += 1
            
            for y in psne_list
                possible_counts[y] += 1
            end
            
            if length(psne_list) == 1
                unique_counts[psne_list[1]] += 1
            end
        end
        
        L = Dict{NTuple{3, Int}, Float64}()  
        U = Dict{NTuple{3, Int}, Float64}()  
        for y in keys(possible_counts)
            if draws_with_eq == 0
                L[y] = 0.0
                U[y] = 0.0
            else
                L[y] = unique_counts[y] / draws_with_eq
                U[y] = possible_counts[y] / draws_with_eq
            end
        end
        return L, U
    end
    
    function not_rejected(theta::Tuple{Float64,Float64}, sample_outcomes::Vector{NTuple{3,Int}},T::Int64, M::Int=20_000)
        beta, delta = theta

        outcome_counts = Dict{NTuple{3, Int}, Int}(y => 0 for y in possible_outcomes)
        for y in sample_outcomes
            outcome_counts[y] += 1
        end
        L, U = estimate_bounds(beta, delta, M=M)

        for y in keys(outcome_counts)
            p_hat = outcome_counts[y] / T
            se = sqrt(0.25 / T)  
            if p_hat - z_crit*se > U[y] + 1e-8 || p_hat + z_crit*se < L[y] - 1e-8
                return false  
            end
        end
        return true 
    end

    function find_equilibria(x_list::Vector, beta::AbstractVector, delta::Float64, eps::AbstractVector)

        payoff(j, d_other_sum) = (x_list[j] ⋅ beta) + delta * d_other_sum + eps[j]   # '⋅' is dot product

        equilibria = Tuple[]  
        for d1 in 0:1, d2 in 0:1, d3 in 0:1

            local best1 = true
            if d1 == 1 
                best1 = payoff(1, d2+d3) >= 0
            else 
                best1 = payoff(1, d2+d3) < 0
            end
            local best2, best3
            if d2 == 1
                best2 = payoff(2, d1+d3) >= 0
            else
                best2 = payoff(2, d1+d3) < 0
            end
            if d3 == 1
                best3 = payoff(3, d1+d2) >= 0
            else
                best3 = payoff(3, d1+d2) < 0
            end
            if best1 && best2 && best3
                push!(equilibria, (d1, d2, d3))
            end
        end
        return equilibria
    end


    function H1_outcome(x_list::Vector, beta::AbstractVector, delta::Float64, d::NTuple{3,Int})
        thresholds = Tuple{Float64,Float64,Float64}() 
        for j in 1:3
            other_in = sum(d[k] for k in 1:3 if k != j) 
            thresholds[j] = -((x_list[j] ⋅ beta) + delta * other_in)
        end
        local prob = 1.0
        for j in 1:3
            if d[j] == 1
                prob *= (1 - Φ(thresholds[j]))   
            else
                prob *= Φ(thresholds[j])         
            end
        end
        return prob
    end

    function bounds_all_outcomes(x_list::Vector, beta::AbstractVector, delta::Float64; nsim::Int=1000000)
        outcomes = [(d1,d2,d3) for d1 in 0:1, d2 in 0:1, d3 in 0:1]  
        unique_count = Dict(o => 0 for o in outcomes)  
        possible_count = Dict(o => 0 for o in outcomes) 

        for _ in 1:nsim
            epsilon = [randn() for j in 1:3] 
            eq_list = find_equilibria(x_list, beta, delta, epsilon)
            if length(eq_list) == 1
                unique_outcome = eq_list[1]
                unique_count[unique_outcome] += 1
                possible_count[unique_outcome] += 1
            else
                for o in eq_list
                    possible_count[o] += 1
                end
            end
        end

        H1 = Dict(o => unique_count[o] / nsim for o in outcomes)
        H2 = Dict(o => possible_count[o] / nsim for o in outcomes)
        return H1, H2
    end

    function moment_distance(theta::Tuple{Float64,Float64}, sample_outcomes::Vector{NTuple{3,Int}}, x_list::Vector)
        possible_outcomes = [(0,0,0),(0,0,1),(0,1,0),(0,1,1),(1,0,0),(1,0,1),(1,1,0),(1,1,1)]
        emp_counts = Dict(o => 0 for o in possible_outcomes)
        for outcome in sample_outcomes
            emp_counts[outcome] += 1
        end
        emp_probs = Dict(o => emp_counts[o] / length(sample_outcomes) for o in possible_outcomes)
        
        beta, delta = theta
        total_violation = 0.0
    
        H1, H2 = bounds_all_outcomes(x_list, beta, delta)
        for d in possible_outcomes
            violation = max(0, H1[d] - emp_probs[d]) + max(0, emp_probs[d] - H2[d])
            total_violation += violation^2 
        end
        return sqrt(total_violation)
    end
    # =============================================================================================
    # =============================================================================================


    # =============================================================================================
    # ====  Monte‑Carlo Study Functions
    # =============================================================================================
    using Distributed, Random, Statistics, Distributions, LinearAlgebra

    function mc_simulate_dataset(T::Int, theta::Tuple{Float64,Float64}; rng::AbstractRNG = Random.default_rng())
        beta, delta = theta
        tuple_outcomes = [(0,0,0),(1,0,0),(0,1,0),(1,1,0),(0,0,1),(1,0,1),(0,1,1),(1,1,1)]
        rho   = 0.1
        sigma = fill(rho, 3, 3);  sigma[diagind(sigma)] .= 1.0
        mvn   = MvNormal(sigma)

        outcomes   = Vector{NTuple{3,Int}}(undef, T)
        covariates = Vector{Vector{Float64}}(undef, T)

        for t in 1:T
            x  = randn(rng, 3)              
            epsilon  = rand(rng, mvn)      
            payoffs(a, others) = x[a] * beta + delta * others + epsilon[a]

            cand_eq = NTuple{3,Int}[]
            for (i, prof) in enumerate(tuple_outcomes)
                y1,y2,y3 = prof
                br1 = payoffs(1, y2+y3) >= 0  ? 1 : 0
                br2 = payoffs(2, y1+y3) >= 0  ? 1 : 0
                br3 = payoffs(3, y1+y2) >= 0  ? 1 : 0
                if (y1==br1) & (y2==br2) & (y3==br3)
                    push!(cand_eq, prof)
                end
            end
            chosen = rand(rng, cand_eq)
            outcomes[t]   = chosen
            covariates[t] = x
        end
        return outcomes, covariates
    end

    function mc_one_replication(rng_seed::Int, T::Int, theta::Tuple{Float64,Float64}, alpha::Float64)
        println("Running replication with seed: ", rng_seed)
        rng = MersenneTwister(rng_seed)
        data_out, data_cov = mc_simulate_dataset(T, theta; rng = rng)
        res = cox_shi_test(data_out, data_cov, theta, alpha; debug = true)
        return !res.reject         
    end
    # =============================================================================================
    # =============================================================================================

end



function test_param(param, data, x_list; add_sharp_bounds = false)
    beta, delta = param
    res = cox_shi_test(data, x_list, (beta, delta), 0.05, debug=true, add_sharp_bounds=add_sharp_bounds)
    return (beta = beta, delta = delta, ok = !res.reject)  
end


# =============================================================================================
# ====  Monte‑Carlo Study Functions
# =============================================================================================
using Distributed, Random, Statistics, Distributions, LinearAlgebra
function mc_coverage(R::Int64   = 1000, T::Int64   = 100, theta::Tuple{Float64,Float64} = (1.0, 1.5), alpha::Float64 = 0.05)
    seeds = rand(1:10^9, R)           
    results = map(seed -> mc_one_replication(seed, T, theta, alpha), seeds)
    covered = count(results)
    rate    = covered / R
    stderr  = sqrt(rate*(1-rate) / R)
    ci95    = (rate - 1.96*stderr, rate + 1.96*stderr)
    println("------------------------------------------------------------")
    println("Cox–Shi Monte‑Carlo coverage,  T = $T,  replications = $R")
    println("True θ = ", theta, ",  nominal level = ", 100*(1-alpha), "%")
    println("Empirical coverage = ", round(rate*100, digits=2), "%")
    println("95% CI for coverage = (",
            round(ci95[1]*100, digits=2), "%, ",
            round(ci95[2]*100, digits=2), "%)")
    println("------------------------------------------------------------")
    return rate

end
# =============================================================================================
# =============================================================================================




const beta_true = 1.0
const delta_true = 1.5
using Random, Distributions, Printf, Plots
Random.seed!(123)

# -----
const _RUN_T_SMALL      = true
const _RUN_T_LARGE      = true
const _RUN_DIAGNOSTIC_1 = true
const _RUN_DIAGNOSTIC_2 = true
# -----
# -----
const _RUN_MC_STUDY      = true
const _RUN_GRAPH_COMPARE = true
const _RUN_ALT_DATA_GEN  = true
const _RUN_SHARP_BOUNDS  = true

const grid_length_betas  = 10     
const grid_length_deltas = 10
const T_small            = 100
const T_large            = 1_000

if _RUN_T_SMALL
    data = simulate_dataset(beta_true, delta_true, T_small)
    x_list = [rand(Uniform(-1,1), PLAYERS) for _ in 1:T_small]


    if _RUN_DIAGNOSTIC_1
        println("=== Diagnostic 1: bounds at true ===")
        Pmin, Pmax = compute_bounds((beta_true, delta_true), x_list)
        emp = Dict(o => count(y -> y == o, data) / T_small for o in tuple_outcomes)
        for o in tuple_outcomes
            @printf("%s: [%.4f, %.4f, %.4f]\n", o, Pmin[o], emp[o], Pmax[o])
        end
    end
    if _RUN_DIAGNOSTIC_2
        println("=== Diagnostic 2: test-stat at true ===")
        Tn, df, crit, rej = cox_shi_test(data, x_list, (beta_true, delta_true), 0.05, debug=true)
        @printf("Tn=%.4f, df=%d, crit=%.4f, reject=%s\n", Tn, df, crit, string(rej))
    end

    betas = range(0.5, 1.5, length=grid_length_betas)
    deltas = range(0.5, 2.0, length=grid_length_deltas)

    params = [(beta, delta) for beta in betas for delta in deltas]
    
    results = map(param -> test_param(param, data, x_list), params)

    # Extract results
    accepted = [res.ok for res in results]
    bs = [res.beta for res in results]
    ds = [res.delta for res in results]

    println("Accepted ", count(identity, accepted), "/", length(accepted))

    # =====
    # Plot T_small
    plt_t_small = scatter(bs[accepted], ds[accepted]; color=:blue, label="Accept")
    scatter!(plt_t_small, bs[.!accepted], ds[.!accepted]; color=:red, label="Reject")
    scatter!(plt_t_small, [beta_true], [delta_true]; marker=:star5, ms=10, color=:black, label="True")
    Z_small = reshape([ok ? 1 : 0 for ok in accepted], length(deltas), length(betas))
    contour!(plt_t_small, betas, deltas, Z_small; levels=[0.5], linewidth=2, color=:black, label="Boundary")
    xlabel!(plt_t_small, "β")
    ylabel!(plt_t_small, "δ")
    title!(plt_t_small, "Cox-Shi 95% CR (T = $T_small)")
    savefig(plt_t_small, "cox_shi_cr_T$T_small.png")
    # =====
end

if _RUN_T_LARGE
    data_large = simulate_dataset(beta_true, delta_true, T_large)
    x_list_large = [rand(Uniform(-1, 1), PLAYERS) for _ in 1:T_large]

    if _RUN_DIAGNOSTIC_1
        println("\n=== Diagnostic: bounds at true (T = $(T_large)) ===")
        Pmin_large, Pmax_large = compute_bounds((beta_true, delta_true), x_list_large)
        emp_large = Dict(o => count(y -> y == o, data_large) / T_large for o in tuple_outcomes)
        for o in tuple_outcomes
            @printf("%s: [%.4f, %.4f, %.4f]\n", o, Pmin_large[o], emp_large[o], Pmax_large[o])
        end
    end
    if _RUN_DIAGNOSTIC_2
        println("\n=== Diagnostic: test-stat at true (T = $(T_large)) ===")
        Tn_large, df_large, crit_large, rej_large = cox_shi_test(data_large, x_list_large, (beta_true, delta_true), 0.05, debug=true)
        @printf("Tn=%.4f, df=%d, crit=%.4f, reject=%s\n", Tn_large, df_large, crit_large, string(rej_large))
    end

    # --- Build grid over parameter space ---
    betas_grid = range(0.5, 1.5, length=grid_length_betas)
    deltas_grid = range(0.5, 2.0, length=grid_length_deltas)
    params_grid = [(beta, delta) for beta in betas_grid for delta in deltas_grid]

    # --- Compute acceptance across grid for T = 10,000 ---
    results_large = map(param -> test_param(param, data_large, x_list_large), params_grid)
    
    accepted_large = [res.ok for res in results_large]
    bs_large = [res.beta for res in results_large]
    ds_large = [res.delta for res in results_large]

    # =====
    # Plot T_large
    plt_t_large = scatter(bs_large[accepted_large], ds_large[accepted_large]; color=:green, marker=:circle, 
            label="Accept (T=$T_large)", legend=:topleft)
    scatter!(plt_t_large, bs_large[.!accepted_large], ds_large[.!accepted_large]; color=:orange, marker=:circle, 
            label="Reject (T=$T_large)")
    scatter!(plt_t_large, [beta_true], [delta_true]; marker=:star5, ms=12, color=:black, label="True Parameter (β,δ)")
    Z_large = reshape([ok ? 1 : 0 for ok in accepted_large], length(deltas_grid), length(betas_grid))
    contour!(plt_t_large, betas_grid, deltas_grid, Z_large; levels=[0.5], linewidth=2, color=:green, 
            label="Boundary (T=$T_large)")
    xlabel!(plt_t_large, "β")
    ylabel!(plt_t_large, "δ")
    title!(plt_t_large, "Cox-Shi 95% CR (T = $T_large)")
    savefig(plt_t_large, "cox_shi_cr_T$T_large.png")
    # =====
end 


if _RUN_GRAPH_COMPARE
    # =====
    # Plot Both
    plt_compare = scatter(bs_large[accepted_large], ds_large[accepted_large]; color=:green, marker=:circle, 
            label="Accept (T=$T_large)", legend=:topleft)
    scatter!(plt_compare, bs_large[.!accepted_large], ds_large[.!accepted_large]; color=:orange, marker=:circle, 
            label="Reject (T=$T_large)")
    scatter!(plt_compare, [beta_true], [delta_true]; marker=:star5, ms=12, color=:black, label="True Parameter (β,δ)")
    contour!(plt_compare, betas_grid, deltas_grid, Z_large; levels=[0.5], linewidth=2, color=:green, 
            label="Boundary (T=$T_large)")
    scatter!(plt_compare, bs[accepted], ds[accepted]; color=:blue, marker=:square, label="Accept (T=$T_small)")
    scatter!(plt_compare, bs[.!accepted], ds[.!accepted]; color=:red, marker=:square, label="Reject (T=$T_small)")
    contour!(plt_compare, betas_grid, deltas_grid, Z_small; levels=[0.5], linewidth=2, color=:blue, 
            label="Boundary (T=$T_small)")
    xlabel!(plt_compare, "β")
    ylabel!(plt_compare, "δ")
    title!(plt_compare, "Comparison of Cox–Shi Confidence Regions (T=$T_small vs T=$T_large)")
    savefig(plt_compare, "cox_shi_comparison.png")
end 

if _RUN_MC_STUDY
    const MC_T::Int64 = 100
    const MC_R::Int64 = 100
    const MC_ALPHA::Float64 = 0.05
    const MC_THETA::Tuple{Float64,Float64} = (beta_true, delta_true)

    println("=== Monte Carlo Study ===")
    println("Cox–Shi Monte‑Carlo coverage,  T = $MC_T,  replications = $MC_R")
    println("True θ = ", MC_THETA)
    ret = mc_coverage(MC_R, MC_T, MC_THETA, MC_ALPHA)
end


if _RUN_ALT_DATA_GEN
    const MC_T::Int64 = 100
    const MC_R::Int64 = 100
    const MC_ALPHA::Float64 = 0.05
    const ALT_THETA::Tuple{Float64,Float64} = (0.5, 3.0)

    println("=== Monte Carlo Study ===")
    println("Cox–Shi Monte‑Carlo coverage,  T = $MC_T,  replications = $MC_R")
    println("True θ = ", ALT_THETA)
    ret = mc_coverage(MC_R, MC_T, ALT_THETA, MC_ALPHA)
end



if _RUN_SHARP_BOUNDS
    data = simulate_dataset(beta_true, delta_true, T_small)
    x_list = [rand(Uniform(-1,1), PLAYERS) for _ in 1:T_small]


    if _RUN_DIAGNOSTIC_1
        println("=== Diagnostic 1: bounds at true ===")
        Pmin, Pmax = compute_bounds((beta_true, delta_true), x_list)
        emp = Dict(o => count(y -> y == o, data) / T_small for o in tuple_outcomes)
        for o in tuple_outcomes
            @printf("%s: [%.4f, %.4f, %.4f]\n", o, Pmin[o], emp[o], Pmax[o])
        end
    end
    if _RUN_DIAGNOSTIC_2
        println("=== Diagnostic 2: test-stat at true ===")
        Tn, df, crit, rej = cox_shi_test(data, x_list, (beta_true, delta_true), 0.05, debug=true)
        @printf("Tn=%.4f, df=%d, crit=%.4f, reject=%s\n", Tn, df, crit, string(rej))
    end

    betas = range(0.5, 1.5, length=5)
    deltas = range(0.5, 2.0, length=5)

    params = [(beta, delta) for beta in betas for delta in deltas]
    
    results = map(param -> test_param(param, data, x_list, add_sharp_bounds = true), params)

    # Extract results
    accepted = [res.ok for res in results]
    bs = [res.beta for res in results]
    ds = [res.delta for res in results]

    println("Accepted ", count(identity, accepted), "/", length(accepted))

    # =====
    # Plot T_small
    plt_t_small = scatter(bs[accepted], ds[accepted]; color=:blue, label="Accept")
    scatter!(plt_t_small, bs[.!accepted], ds[.!accepted]; color=:red, label="Reject")
    scatter!(plt_t_small, [beta_true], [delta_true]; marker=:star5, ms=10, color=:black, label="True")
    Z_small = reshape([ok ? 1 : 0 for ok in accepted], length(deltas), length(betas))
    contour!(plt_t_small, betas, deltas, Z_small; levels=[0.5], linewidth=2, color=:black, label="Boundary")
    xlabel!(plt_t_small, "β")
    ylabel!(plt_t_small, "δ")
    title!(plt_t_small, "Cox-Shi With Sharp Bounds 95% CR (T = $T_small)")
    savefig(plt_t_small, "cox_shi_sharp_cr_T$T_small.png")
    # =====
end
