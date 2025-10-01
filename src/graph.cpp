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
    node->name = "t" + std::to_string(t->id);
    switch (t->op)
    {
    case Op::CONST:
        node->arg = t->const_value;
    default:
        node->arg = t->const_value;
    }
    for (auto &child : t->src)
    {
        node->src.push_back(lower(child));
    }

    return node;
}
void ComputationGraph::optimize(){
    for(auto &i: this->lowered){
        if (i.second->src.size() < 2) continue;
        if(i.second->src[0]->op == Op::CONST && i.second->src[1]->op == Op::CONST){

            float a{};
            float b{};
            if(std::holds_alternative<float>(i.second->src[0]->arg) && std::holds_alternative<float>(i.second->src[1]->arg)){
                a = std::get<float>(i.second->src[0]->arg);
                b =  std::get<float>(i.second->src[1]->arg);
                
            }else{
                break;
            }
            std::string name = i.second->name;
            i.second->src.clear();
            auto node  = std::make_shared<IOp>(IOp{Op::CONST, Dtype::FLOAT,a+b,  {},name});
            i.second->src.push_back(node);
        }
    }
}
/*

void ComputationGraph::render()
{
    std::cout << "rendered\n";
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
        float x_arg = std::get<float>(x->arg);
        out += ", arg=" + std::to_string(x_arg);
    }else if(std::holds_alternative<std::string>(x->arg)){
        out+=", arg=" + std::get<std::string>(x->arg);
    }
    out+= " name=" +  x->name;
        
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