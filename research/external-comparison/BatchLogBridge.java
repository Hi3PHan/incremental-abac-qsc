import edu.dar.algo.ABACMiner;
import edu.dar.util.*;
import java.io.*;
import java.util.*;

/** I/O adapter only: invokes the unmodified author DBSec 2014 miner. */
public class BatchLogBridge {
  static void normalizeEmptySets(HashMap<String,HashMap<String,HashSet<String>>> entities,
                                 HashMap<String,Attribute> attributes) {
    // The release's text parser reads {} as {""}. Restore the input empty set
    // before invoking the miner; do not change missing attributes or the learner.
    for (Map.Entry<String,Attribute> a : attributes.entrySet()) {
      if(a.getValue().getvType()!=ValueType.Set) continue;
      HashSet<HashSet<String>> domain = new HashSet<>();
      for(HashMap<String,HashSet<String>> values:entities.values()) {
        HashSet<String> v=values.get(a.getKey());
        if(v!=null) {v.remove("");domain.add(new HashSet<>(v));}
      }
      a.getValue().setSetDomain(domain);
    }
  }
  public static void main(String[] args) throws Exception {
    Parser.parseInputABACFile(args[0]); // attribute catalogue, with NO policy rules
    if (!Parser.config.getRuleList().isEmpty()) throw new IllegalArgumentException("policy leakage");
    normalizeEmptySets(Parser.config.getUserAttrInfo(),Parser.config.getUserAttrSet());
    normalizeEmptySets(Parser.config.getResourceAttrInfo(),Parser.config.getResourceAttrSet());
    HashSet<Triple<String,String,String>> observed = new HashSet<>();
    HashMap<Triple<String,String,String>,Double> freq = new HashMap<>();
    ArrayList<LogEntry> logs = new ArrayList<>();
    try (BufferedReader in = new BufferedReader(new FileReader(args[1]))) {
      String line; int id = 0;
      while ((line = in.readLine()) != null) {
        String[] p = line.split("\t");
        Triple<String,String,String> t = new Triple<>(p[0],p[2],p[1]);
        observed.add(t); freq.put(t,Double.parseDouble(p[3]));
        Parser.config.getOps().add(p[2]);
        LogEntry e = new LogEntry(p[0],p[1],p[2],id++);e.freq=Double.parseDouble(p[3]);logs.add(e);
      }
    }
    Parser.config.setLogInducedUP(observed);
    Parser.config.setCoveredUP(new HashSet<>(observed));
    Parser.config.setLogs(logs);Parser.config.setLogToProbability(freq);
    // Fixed author defaults: Qrul, w'_o=1.2, w_o=10. No completeness oracle.
    long start=System.nanoTime();
    ABACMiner.mineABACPolicy(Parser.config,false,0);
    double seconds=(System.nanoTime()-start)/1e9;
    ResearchFlatExport.write(ABACMiner.resultRules,Parser.config,args[2]+".native.json");
    try(PrintWriter out=new PrintWriter(args[2]+".semantics.json")) {
      List<String> rs=new ArrayList<>();
      for(Rule r:ABACMiner.resultRules) {
        List<String> triples=new ArrayList<>();
        for(Triple<String,String,String> t:ABACMiner.computeCoveredUPTriple(r,Parser.config))
          triples.add("["+ResearchFlatExport.quote(t.getFirst())+","+ResearchFlatExport.quote(t.getThird())+","+ResearchFlatExport.quote(t.getSecond())+"]");
        Collections.sort(triples);
        rs.add("{\"wsc\":"+r.getSize()+",\"text\":"+ResearchFlatExport.quote(r.toString())+",\"permissions\":["+String.join(",",triples)+"]}");
      }
      out.println("{\"seconds\":"+seconds+",\"rules\":["+String.join(",",rs)+"]}");
    }
  }
}
