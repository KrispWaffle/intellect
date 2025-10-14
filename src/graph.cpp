#include "graph.hpp"
#include "tensor.hpp"
#include <iostream>
#include <chrono>
#include <thread>

size_t ComputationGraph::size() const
{
    return computation.size();
}

void ComputationGraph::clear()
{
    computation.clear();
}

int ComputationGraph::print(const std::shared_ptr<Tensor> &t, int depth)
{

    std::cout << "\r";
    std::string indent(depth * 2, ' ');
    std::cout << indent << "Tensor op=" << static_cast<int>(t->op) << " id=" << t->id << "\n";
    for (auto &s : t->src)
    {
        print(s, depth + 1);
    }
    return 0;
}
std::string op_to_str(Op op)
{
    switch (op)
    {
    case Op::ADD:
        return "ADD";
    case Op::SUB:
        return "SUB";
    case Op::MUL:
        return "MUL";
    case Op::DIV:
        return "DIV";
    case Op::CONST:
        return "CONST";
    case Op::STORE:
        return "STORE";
    case Op::BUFFER:
        return "BUFFER";
    case Op::ARRAY:
        return "ARRAY";
    default:
        return "UNK";
    }
}

std::string dtype_to_str(Dtype dt)
{
    switch (dt)
    {
    case Dtype::FLOAT:
        return "float";

    default:
        return "unk";
    }
}
// from tensor to IOp
IOpPtr ComputationGraph::lower(const std::shared_ptr<Tensor> &t)
{

    auto it = lowered.find(t->id);
    if (it != lowered.end())
        return it->second;

    auto node = std::make_shared<IOp>();
    lowered[t->id] = node;

    node->op = t->op;
    node->dtype = Dtype::FLOAT;
    switch (t->op)
    {
    case Op::CONST:
        
        node->arg = std::get<float>(t->data);
        break;
    case Op::ARRAY:{
        
        if(std::holds_alternative<float*>(t->data)){
            auto buffer = std::make_shared<IOp>();
            buffer->op = Op::BUFFER;
            buffer->arg = static_cast<int>(t->numel);
            node->src.push_back(buffer);
        }else{
            break;
        }
        
    }
        
    }
    for (auto &child : t->src)
    {
        node->src.push_back(lower(child));
    }

    return node;
}
void ComputationGraph::optimize(){
    for(auto  &i: this->lowered){
        auto node = i.second;
        if (node->src.size() < 2) continue;
        if(node->src[0]->op == Op::CONST && node->src[1]->op == Op::CONST){

            float val1{};
            float val2{};
            float result{};
            if(std::holds_alternative<float>(node->src[0]->arg) && std::holds_alternative<float>(node->src[1]->arg)){
                val1 = std::get<float>(node->src[0]->arg);
                val2 = std::get<float>(node->src[1]->arg);
                
            }else{
                continue;
            }
            switch (node->op) {
                    case Op::ADD: result = val1 + val2; break;
                    case Op::SUB: result = val1 - val2; break;
                    case Op::MUL: result = val1 * val2; break;
                    case Op::DIV: result = val1 / val2; break; 
                    default: continue; 
                }
   
            node->src.clear();
            node->dtype = Dtype::FLOAT;
            node->arg=result;
            node->op = Op::CONST;

        }
    }
}

/*

void ComputationGraph::optimize2() {
    std::unordered_map<IOpPtr, IOpPtr> replacements;


    for (auto const& [id, op_ptr] : this->lowered) {
        if (op_ptr->src.size() != 2) continue;

        IOpPtr src0 = op_ptr->src[0];
        IOpPtr src1 = op_ptr->src[1];

        if (replacements.count(src0)) src0 = replacements[src0];
        if (replacements.count(src1)) src1 = replacements[src1];

        if (src0->op == Op::CONST && src1->op == Op::CONST) {
            if (std::holds_alternative<float>(src0->arg) && std::holds_alternative<float>(src1->arg)) {
                float val1 = std::get<float>(src0->arg);
                float val2 = std::get<float>(src1->arg);
                float result = 0.0f;

                switch (op_ptr->op) {
                    case Op::ADD: result = val1 + val2; break;
                    case Op::SUB: result = val1 - val2; break;
                    case Op::MUL: result = val1 * val2; break;
                    case Op::DIV: result = val1 / val2; break; 
                    default: continue; 
                }
   
                auto new_const_node = std::make_shared<IOp>(IOp{Op::CONST, Dtype::FLOAT, result, {}});
                std::cout << "Optimized\n";
                replacements[op_ptr] = new_const_node;
            }
        }
    }

    if (replacements.empty()) return; 
    for (auto const& [id, op_ptr] : this->lowered) {
        for (size_t i = 0; i < op_ptr->src.size(); ++i) {
            if (replacements.count(op_ptr->src[i])) {
                op_ptr->src[i] = replacements[op_ptr->src[i]];
            }
        }
    }
}
*/

std::string ComputationGraph::pretty_print(IOp *x, std::unordered_map<IOp *, std::tuple<int, int, bool>> &cache, int d = 0)
{
    if (cache.find(x) != cache.end() && std::get<2>(cache[x]))
    {
        return std::string(d, ' ') + "x" + std::to_string(std::get<0>(cache[x]));
    }

    if (cache.find(x) == cache.end())
    {
        cache[x] = {0, 0, false};
    }

    auto &entry = cache[x];

    for (auto &s : x->src)
    {
        if (cache.find(s.get()) == cache.end())
        {
            cache[s.get()] = {0, 0, false};
        }
        auto &child = cache[s.get()];
        std::get<1>(child)++;
    }

    std::get<0>(entry) = (int)cache.size() - 1;

    std::get<2>(entry) = true;

    std::string out(d, ' ');
    if (std::get<1>(entry) > 1)
    {
        out += "x" + std::to_string(std::get<0>(entry)) + ":=";
    }

    out += "IOp(" + op_to_str(x->op) + ", " + dtype_to_str(x->dtype);
    if (std::holds_alternative<float>(x->arg)){
        out+=", arg=" + std::to_string(std::get<float>(x->arg));
    }else if(std::holds_alternative<std::string>(x->arg)){
        out+=", arg=" + std::get<std::string>(x->arg);
    }else if(std::holds_alternative<int>(x->arg)){
        int x_arg = std::get<int>(x->arg);
        out += ", arg=" + std::to_string(x_arg);
    }
        
    if (!x->src.empty())
    {
        out += ", src=(";
        for (size_t i = 0; i < x->src.size(); i++)
        {
            if (i > 0)
                out += ",";
            out += "\n" + pretty_print(x->src[i].get(), cache, d + 2);
        }
        out += ")";
    }
    out += ")";
    return out;
}

std::string ComputationGraph::pretty_print(IOp *root)
{
    /*
        Cache
        0: Node ID
        1: Ref count
        2: Printed Flag
    */
    std::unordered_map<IOp *, std::tuple<int, int, bool>> cache;
    cache[root] = {0, 1, false};
    return pretty_print(root, cache, 0);
}